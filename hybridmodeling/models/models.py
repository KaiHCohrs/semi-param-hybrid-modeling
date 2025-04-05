
import sys
import os
import itertools
from functools import partial
from pathlib import Path
import pdb

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random as orandom
import copy

import jax
from jax import grad, vmap, random, jit
from jax import numpy as jnp
from jax.example_libraries import optimizers
import jax.random as jrd
from jax.example_libraries.optimizers import optimizer, make_schedule, l2_norm
from jax.lax import cond
from jax.numpy import sin, cos, exp
import jax_metrics as jm

from .building_blocks import MLP, MLPDropout, create_network #, RespirationModel

from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
from hybridmodeling.datasets.loaders import CustomBootstrapLoader
from flax.training import train_state

from tqdm import trange
import optax

from flax.training import train_state
from typing import Any

from typing import NamedTuple

import chex
import optax.tree_utils as otu
from sympy import symbols, sympify, lambdify
from scipy.optimize import minimize

class TrainState(train_state.TrainState):
    batch_stats: Any

class EnsembleHybridJNN(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, equation_config, seed=1):
        
        # Load configs
        self.model_config = model_config
        self.trainer_config = trainer_config
        self.equation_config = equation_config

        self.parameters = equation_config['parameter_values'].keys()
        self.fp = equation_config['fp']
        for i in range(10):
            self.fp = self.fp.replace(f"x{i}", f"x[{i}]")
        
        # Make sure that NN is positive for certain cases
        if equation_config['type'] == 'fp / fa' or equation_config['type'] == 'a0 / (fp + fa)':
            self.model_config['final_nonlin'] = True
        if 'comment' in equation_config.keys():            
            if equation_config['comment'] == 'positive':
                self.model_config['final_nonlin'] = True

        if 'seed' in model_config.keys():
            self.seed = model_config['seed']
        else:
            self.seed = seed
            
        self.model_config['layers'][0] = len(self.equation_config['fa_input'])
        self.equation = equation_config['type'] #'fa' #
        
        self.fa_input = jnp.array(equation_config['fa_input'])

        self.layers = self.model_config['layers']
        self.final_nonlin = self.model_config['final_nonlin']
        self.p = self.model_config['dropout_p']

        # Regularization Hyperparameter
        self.l1_decay = self.trainer_config['l1_decay']
        self.weight_decay = self.trainer_config['weight_decay']
        self.l1_net_decay = self.trainer_config['l1_net_decay']
        self.l2_net_decay = self.trainer_config['l2_net_decay']

        self.split = self.trainer_config['split']
        self.ensemble_size = self.model_config['ensemble_size']
        self.iterations = self.trainer_config['iterations']
                
        self.init_net, self.apply_net = create_network(self.model_config)

        # Logger
        self.itercount = itertools.count()
        self.loss_log = []
        
        self.train_log = []
        self.val_log = []
        self.test_log = []
        self.train_GT_log = []
        self.val_GT_log = []
        self.test_GT_log = []

        
        self.loss_test_log = [jnp.array(self.ensemble_size*[jnp.inf])]
        self.params_log = []

    def apply_hybrid(self, fa_output, params, inputs):
        x = inputs
        fa = fa_output
        locals().update({param: params[i] for i, param in enumerate(self.parameters)})
        fp = eval(self.fp)
        return eval(self.equation)
        
    def net_forward(self, net_params, params, state, inputs):    
        fa_outputs, updated_states = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats},x=inputs[:,self.fa_input], train=True, mutable=['batch_stats'])
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(fa_outputs, params, inputs)
        return outputs, updated_states
        
    def net_forward_test(self, net_params, params, state, inputs):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats},
        x=inputs[:,self.fa_input], train=False)
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(fa_outputs, params, inputs)
        return outputs

    def l1_regularization(self, net_params, l1_decay):
        return l1_decay * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(net_params))

    def l2_regularization(self, net_params, weight_decay):
        return weight_decay * jnp.sqrt(sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(net_params)))

    def l1_net_regularization(self, net_params, state, inputs, l1_net_decay):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats}, x=inputs[:,self.fa_input], train=False)
        return l1_net_decay * jnp.sum(jnp.abs(fa_outputs))

    def l2_net_regularization(self, net_params, state, inputs, l2_net_decay):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats}, x=inputs[:,self.fa_input], train=False)
        return l2_net_decay * jnp.sqrt(jnp.sum(jnp.square(fa_outputs)))

    def loss(self, net_params, params, state, batch):
        inputs, targets = batch
        # Compute forward pass
        outputs, updated_states = self.net_forward(net_params, params, state, inputs)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2) + regularization
        return loss, updated_states
    
    def loss_with_fixed_net_params(self, params, net_params, all_state, batch):
        loss_value, _ = self.loss(net_params, params, all_state, batch)
        return loss_value  # Only return the scalar loss value for linesearch

    def monitor_loss(self, net_params, params, state, batch):
        inputs, targets = batch
        loss_value, _ = self.loss(net_params, params, state, batch)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        RMSE_value = loss_value - regularization
        return RMSE_value, loss_value
        
    def monitor_loss_test(self, net_params, params, state, batch):
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, params, state, inputs)
        RMSE_value = jnp.mean((targets - outputs)**2)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        loss_value = RMSE_value + regularization
        return RMSE_value, loss_value
    
    # Define the update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, state, params, opt_state_params, batch):
        # Update the network parameters
        (l, updated_state), grads_net = jax.value_and_grad(self.loss, argnums=0, has_aux=True)(state.params, params, state, batch)
        state = state.apply_gradients(grads=grads_net)
        state = state.replace(batch_stats=updated_state['batch_stats'])
        
        # Update the physical parameter
        (loss_value, updated_param_state) , grads_params = jax.value_and_grad(self.loss, argnums=1, has_aux=True)(state.params, params, state, batch)
        updates_params, opt_state_params = self.optimizer_params.update(grads_params, opt_state_params, params, value=loss_value, grad=grads_params, value_fn=self.loss_with_fixed_net_params, net_params=state.params, all_state=state, batch=batch)
        params = optax.apply_updates(params, updates_params)
                
        return state, params, opt_state_params, grads_params
    
    # Functions for storing best states
    def update_best_weights(self, net, params, it, net_best, params_best, it_best, counter):
        counter = jnp.array(0, dtype=counter.dtype)
        return net, params, it, counter
        
    def keep_best_weights(self, net, params, it, net_best, params_best, it_best, counter):
        counter = counter + 1
        return net_best, params_best, it_best, counter
        
    def store_best(self, update, net, params, it, net_best, params_best, it_best, counter):
        return jax.lax.cond(update, self.update_best_weights, self.keep_best_weights, net, params, it, net_best, params_best, it_best, counter)

    # Functions for reseting model upon decay
    def keep_current_weights(self, net, params, net_best, params_best):
        return net, params

    def restore_best_weights(self, net, params, net_best, params_best):
        return net_best, params_best

    def restore_best(self, decay, net, params, net_best, params_best):
        return jax.lax.cond(decay, self.restore_best_weights, self.keep_current_weights, net, params, net_best, params_best)

    # Functions for updating learning rates
    def update_lr(self, learning_rates, counter, decay_factor):
        learning_rates = learning_rates * decay_factor
        counter = jnp.array(0, dtype=counter.dtype)
        return learning_rates, counter
        
    def keep_lr(self, learning_rates, counter, decay_factor):
        return learning_rates, counter
        
    def decay_step(self, decay, learning_rates, counter, decay_factor):
        return jax.lax.cond(decay, self.update_lr, self.keep_lr, learning_rates, counter, decay_factor)

    def batch_normalize(self, data_val, norm_const):
        X, y = data_val

        (mu_X, sigma_X), (mu_y, sigma_y) = norm_const
        X = (X - mu_X)/sigma_X
        y = (y - mu_y)/sigma_y
        
        return [X, y]
    

    # Optimize parameters in a loop
    def fit(self, X, y):
        rng_key=random.PRNGKey(self.seed)
        nIter = self.iterations

        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        test_input = jnp.ones(X[:,self.fa_input].shape)
        self.net = vmap(self.init_net, in_axes=(0, None, None))(keys_1,test_input,True)
        
        # Split variables into params and batch_stats
        self.net_params = self.net['params']
        self.net_batch_stats = self.net['batch_stats']

        #schedule_net_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_net'], transition_steps=self.trainer_config['transition_steps_net'], decay_rate=self.trainer_config['decay_rate_net'])
        schedule_net_params = self.trainer_config['init_lr_net']
        self.optimizer_net_params = optax.chain(
                    optax.inject_hyperparams(optax.adamw)(
                        learning_rate=schedule_net_params,  # Initial learning rate
                        weight_decay=self.trainer_config['weight_decay'],  # Weight decay
                )
        )

        self.state = vmap(lambda params, batch_stats: TrainState.create(apply_fn=self.apply_net, params=params, batch_stats=batch_stats, tx=self.optimizer_net_params))(self.net_params, self.net_batch_stats)        
 
        if 'initial_guess' in self.equation_config.keys():
            self.params = jax.random.normal(k2,(self.ensemble_size, len(self.parameters)))
            self.params = np.array(list(self.equation_config['uncertainty'].values())).reshape(1, -1) * self.params + np.array(list(self.equation_config['initial_guess'].values())).reshape(1, -1)
        else:
            self.params = jax.random.uniform(k2,(self.ensemble_size, len(self.parameters)), minval=-10, maxval=10)   
        
        schedule_params = self.trainer_config['init_lr_params']
        if self.trainer_config['optimizer'] == 'sgd':
            self.optimizer_params = optax.chain(
                                    optax.clip(1.0),
                                    optax.inject_hyperparams(optax.sgd)(
                                        learning_rate=schedule_params,
                                        )
                                    )
        elif self.trainer_config['optimizer'] == 'LBFGS':
            linesearch = optax.scale_by_backtracking_linesearch(max_backtracking_steps=30)
            self.optimizer_params = optax.lbfgs(learning_rate=schedule_params,
                                               memory_size=50,
                                               scale_init_precond=True,
                                               linesearch=linesearch
            )
        elif self.trainer_config['optimizer'] == 'adam':
            self.optimizer_params = optax.chain(
                                    optax.inject_hyperparams(optax.adam)(
                                    learning_rate=schedule_params,
                                    ),
                                    optax.inject_hyperparams(optax.scale_by_zoom_linesearch)(
                                    max_linesearch_steps=100,
                                    initial_guess_strategy='one',
                                    #max_learning_rate=schedule_params
                                    )
            )
        
        self.opt_state_params = vmap(self.optimizer_params.init)(self.params)

        # Potentially reformat y
        if len(y.shape) == 1:
            y = y[:,None]
        X, y = jnp.array(X), jnp.array(y)
        
        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        
        dataset = CustomBootstrapLoader(X, y, self.trainer_config['batch_size'], self.ensemble_size, split=self.split, rng_key=rng_key_loader)
        self.net_best = copy.deepcopy(self.net_params)
        self.params_best = self.params

        self.it_best = jnp.zeros(self.ensemble_size)
        self.counter = jnp.zeros(self.ensemble_size)
        self.lr_net = jnp.ones(self.ensemble_size) * self.trainer_config['init_lr_net']
        self.lr_params = jnp.ones(self.ensemble_size) * self.trainer_config['init_lr_params']
        self.maximize = -1 if self.trainer_config['maximize'] else 1
        finalized = jnp.zeros(self.ensemble_size, dtype=bool)

        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0, 0, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, 0, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0, 0, 0)))
        v_store_best = vmap(self.store_best, in_axes = (0, 0, 0, 0, 0, 0, 0, 0))
        v_restore_best = vmap(self.restore_best, in_axes = (0, 0, 0, 0, 0))
        v_decay_step = vmap(self.decay_step, in_axes = (0, 0, 0, None))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.state, self.params, self.opt_state_params, grads_params = v_step(it,
                                                                            self.state,
                                                                            self.params,
                                                                            self.opt_state_params, 
                                                                            batch)

            # Logger
            self.params_log.append(self.params)
            RMSE_value, loss_value = v_monitor_loss(self.state.params, self.params, self.state, batch)
            self.loss_log.append(loss_value)
            
            # Do we need to normalize?
            if it % 10 == 0:
                RMSE_test_value, loss_test_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_val)
                update = (jnp.array(self.loss_test_log) * self.maximize).min(axis=0)  - self.trainer_config['tolerance'] > loss_test_value * self.maximize

                self.loss_test_log.append(loss_test_value)

                RMSE_train_value, loss_train_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_train)
                self.train_log.append(loss_train_value)
                RMSE_val_value, loss_val_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_val)
                self.val_log.append(loss_val_value)

                # Update best models
                self.net_best, self.params_best, self.it_best, self.counter = v_store_best(update, self.state.params, self.params, jnp.ones(self.ensemble_size) * it, self.net_best, self.params_best, self.it_best, self.counter)
                self.state_best = self.state.replace(params=self.net_best)
                
                # Update LRs
                decay = jnp.array(self.trainer_config['patience']) < self.counter
                decay = ~finalized * decay

                self.lr_net, self.counter = v_decay_step(decay, self.lr_net, self.counter, self.trainer_config['decay_factor'])
                self.lr_params, self.counter = v_decay_step(decay, self.lr_params, self.counter, self.trainer_config['decay_factor'])
                self.state.opt_state[0].hyperparams['learning_rate'] = self.lr_net
                self.opt_state_params[0].hyperparams['learning_rate'] = self.lr_params
                #self.opt_state_params[1].hyperparams['max_learning_rate'] = self.lr_params

                # Reset models with decay
                self.net, self.params = v_restore_best(decay, self.state.params, self.params, self.net_best, self.params_best)
                self.state = self.state.replace(params=self.net)
                # Mark finalized trainings
                finalized = jnp.array(self.lr_net) < self.trainer_config['init_lr_net'] * self.trainer_config['decay_factor']**self.trainer_config['decay_steps']

                best_test_RMSE, best_test_loss = v_monitor_loss_test(self.state_best.params, self.params_best, self.state_best, data_val)
                pbar.set_postfix({'Min/Max loss': f'{RMSE_value.min()}"/"{RMSE_value.max()}', 'Min/Max test loss': f'{RMSE_test_value.min()}"/"{RMSE_test_value.max()}', 'Min/Max best test loss': f'{best_test_RMSE.min()}"/"{best_test_RMSE.max()}'})
                print(self.it_best)
                print(self.counter)
                print(self.lr_net)
                print(self.lr_params)
                print(self.params)
                print(finalized)

                if finalized.all():
                    break
    
        # set to best params
        self.state_best = self.state.replace(params=self.net_best)
        self.state = self.state.replace(params=self.net_best)
        print(self.params_best)

    # Evaluates predictions at test points  
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        normalize = vmap(lambda x, mu, std: (x-mu)/std, in_axes=(0,0,0))
        denormalize = vmap(lambda x, mu, std: x*std + mu, in_axes=(0,0,0))

        x = jnp.tile(x[jnp.newaxis,:,:], (self.ensemble_size, 1, 1))
        inputs = normalize(x, self.mu_X, self.sigma_X)
        
        # net_forward_batched = vmap(self.net_forward_test, (None, None, None, 0))
        samples = vmap(self.net_forward_test, (0, 0, 0, 0))(self.state_best.params, self.params_best, self.state_best, inputs)
        samples = denormalize(samples, self.mu_y, self.sigma_y)
        
        return samples
    
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def predict(self, x):
        # accepts and returns un-normalized data
        samples = self.posterior(x)
        return samples.mean(0).reshape(-1), samples.std(0) 
    
    def score(self, x, y):
        y_pred  = self.predict(x)
        return mean_squared_error(y, y_pred, squared=False), r2_score(y, y_pred)

    def v_mean_squared_error(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)        
        squared_diff = (y_pred - y_true) ** 2
        mse = jnp.mean(squared_diff, axis=1)
        rmse = jnp.sqrt(mse)
        return rmse

    def v_r2_score(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)
        y_mean = jnp.mean(y_true, axis=1)
        total_ss = jnp.sum((y_true - y_mean[:, None]) ** 2, axis=1)
        residual_ss = jnp.sum((y_pred - y_true) ** 2, axis=1)
        r2_score = 1 - (residual_ss / total_ss)        
        return r2_score
    
    def v_l2_loss(self):
        v_l2_regularization = vmap(self.l2_regularization, in_axes = (0, None))
        return v_l2_regularization(self.state.params, 1)

    def v_score(self, x, y):
        y_pred = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class EnsembleJNN(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, equation_config=None, seed=1):
        
        # Load configs
        self.model_config = model_config
        self.trainer_config = trainer_config
        self.equation_config = equation_config

        if 'seed' in model_config.keys():
            self.seed = model_config['seed']
        else:
            self.seed = seed
            
        if self.model_config['layers'][0] is None:
            self.model_config['layers'][0] = len(self.equation_config['input_variables'])
        #self.equation = equation_config['type']
        self.layers = self.model_config['layers']
        self.final_nonlin = self.model_config['final_nonlin']
        self.p = self.model_config['dropout_p']

        # Regularization Hyperparameter
        self.l1_decay = self.trainer_config['l1_decay']
        self.weight_decay = self.trainer_config['weight_decay']
        self.l1_net_decay = self.trainer_config['l1_net_decay']
        self.l2_net_decay = self.trainer_config['l2_net_decay']

        self.split = self.trainer_config['split']
        self.ensemble_size = self.model_config['ensemble_size']
        self.iterations = self.trainer_config['iterations']
                
        self.init_net, self.apply_net = create_network(self.model_config)

        # Logger
        self.itercount = itertools.count()
        self.loss_log = []
        
        self.train_log = []
        self.val_log = []
        self.test_log = []
        self.train_GT_log = []
        self.val_GT_log = []
        self.test_GT_log = []        
        self.loss_test_log = [jnp.array(self.ensemble_size*[jnp.inf])]

    def net_forward(self, net_params, state, inputs):    
        outputs, updated_states = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats},x=inputs, train=True, mutable=['batch_stats'])
        return outputs, updated_states
        
    def net_forward_test(self, net_params, state, inputs):
        outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats}, x=inputs, train=False)
        return outputs

    def l1_regularization(self, net_params, l1_decay):
        return l1_decay * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(net_params))

    def l2_regularization(self, net_params, weight_decay):
        return weight_decay * jnp.sqrt(sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(net_params)))

    def l1_net_regularization(self, net_params, state, inputs, l1_net_decay):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats}, x=inputs, train=False)
        return l1_net_decay * jnp.sum(jnp.abs(fa_outputs))

    def l2_net_regularization(self, net_params, state, inputs, l2_net_decay):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats}, x=inputs, train=False)
        return l2_net_decay * jnp.sqrt(jnp.sum(jnp.square(fa_outputs)))

    def loss(self, net_params, state, batch):
        inputs, targets = batch
        # Compute forward pass
        outputs, updated_states = self.net_forward(net_params, state, inputs)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2) + regularization
        return loss, updated_states
    
    def loss_with_fixed_net_params(self, net_params, all_state, batch):
        loss_value, _ = self.loss(net_params, all_state, batch)
        return loss_value  # Only return the scalar loss value for linesearch

    def monitor_loss(self, net_params, state, batch):
        inputs, targets = batch
        loss_value, _ = self.loss(net_params, state, batch)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        RMSE_value = loss_value - regularization
        return RMSE_value, loss_value
        
    def monitor_loss_test(self, net_params, state, batch):
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, state, inputs)
        RMSE_value = jnp.mean((targets - outputs)**2)
        regularization = self.l1_regularization(net_params, self.l1_decay) + self.l2_regularization(net_params, self.weight_decay) + self.l1_net_regularization(net_params, state, inputs, self.l1_net_decay) + self.l2_net_regularization(net_params, state, inputs, self.l2_net_decay)
        loss_value = RMSE_value + regularization
        return RMSE_value, loss_value
    
    # Define the update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, state, batch):
        # Update the network parameters
        (l, updated_state), grads_net = jax.value_and_grad(self.loss, argnums=0, has_aux=True)(state.params, state, batch)
        state = state.apply_gradients(grads=grads_net)
        state = state.replace(batch_stats=updated_state['batch_stats'])
                
        return state
    
    # Functions for storing best states
    def update_best_weights(self, net, it, net_best, it_best, counter):
        counter = jnp.array(0, dtype=counter.dtype)
        return net, it, counter
        
    def keep_best_weights(self, net, it, net_best, it_best, counter):
        counter = counter + 1
        return net_best, it_best, counter
        
    def store_best(self, update, net, it, net_best, it_best, counter):
        return jax.lax.cond(update, self.update_best_weights, self.keep_best_weights, net, it, net_best, it_best, counter)

    # Functions for reseting model upon decay
    def keep_current_weights(self, net, net_best):
        return net

    def restore_best_weights(self, net, net_best):
        return net_best

    def restore_best(self, decay, net, net_best):
        return jax.lax.cond(decay, self.restore_best_weights, self.keep_current_weights, net, net_best)

    # Functions for updating learning rates
    def update_lr(self, learning_rates, counter, decay_factor):
        learning_rates = learning_rates * decay_factor
        counter = jnp.array(0, dtype=counter.dtype)
        return learning_rates, counter
        
    def keep_lr(self, learning_rates, counter, decay_factor):
        return learning_rates, counter
        
    def decay_step(self, decay, learning_rates, counter, decay_factor):
        return jax.lax.cond(decay, self.update_lr, self.keep_lr, learning_rates, counter, decay_factor)

    def batch_normalize(self, data_val, norm_const):
        X, y = data_val

        (mu_X, sigma_X), (mu_y, sigma_y) = norm_const
        X = (X - mu_X)/sigma_X
        y = (y - mu_y)/sigma_y
        
        return [X, y]
    
    # Optimize parameters in a loop
    def fit(self, X, y):
        rng_key=random.PRNGKey(self.seed)
        nIter = self.iterations

        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        test_input = jnp.ones(X.shape)
        self.net = vmap(self.init_net, in_axes=(0, None, None))(keys_1,test_input,True)
        
        # Split variables into params and batch_stats
        self.net_params = self.net['params']
        self.net_batch_stats = self.net['batch_stats']

        #schedule_net_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_net'], transition_steps=self.trainer_config['transition_steps_net'], decay_rate=self.trainer_config['decay_rate_net'])
        schedule_net_params = self.trainer_config['init_lr_net']
        self.optimizer_net_params = optax.chain(
                    optax.inject_hyperparams(optax.adamw)(
                        learning_rate=schedule_net_params,  # Initial learning rate
                        weight_decay=self.trainer_config['weight_decay'],  # Weight decay
                )
        )

        self.state = vmap(lambda params, batch_stats: TrainState.create(apply_fn=self.apply_net, params=params, batch_stats=batch_stats, tx=self.optimizer_net_params))(self.net_params, self.net_batch_stats)        

        # Potentially reformat y
        if len(y.shape) == 1:
            y = y[:,None]
        X, y = jnp.array(X), jnp.array(y)
        
        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        
        dataset = CustomBootstrapLoader(X, y, self.trainer_config['batch_size'], self.ensemble_size, split=self.split, rng_key=rng_key_loader) #, normalize=True
        self.net_best = copy.deepcopy(self.net_params)

        self.it_best = jnp.zeros(self.ensemble_size)
        self.counter = jnp.zeros(self.ensemble_size)
        self.lr_net = jnp.ones(self.ensemble_size) * self.trainer_config['init_lr_net']
        self.maximize = -1 if self.trainer_config['maximize'] else 1
        finalized = jnp.zeros(self.ensemble_size, dtype=bool)

        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0, 0)))
        v_store_best = vmap(self.store_best, in_axes = (0, 0, 0, 0, 0, 0))
        v_restore_best = vmap(self.restore_best, in_axes = (0, 0, 0))
        v_decay_step = vmap(self.decay_step, in_axes = (0, 0, 0, None))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.state = v_step(it,
                                self.state,
                                batch)

            # Logger
            RMSE_value, loss_value = v_monitor_loss(self.state.params, self.state, batch)
            self.loss_log.append(loss_value)
            
            # Do we need to normalize?
            if it % 20 == 0:
                RMSE_test_value, loss_test_value = v_monitor_loss_test(self.state.params, self.state, data_val)
                update = (jnp.array(self.loss_test_log) * self.maximize).min(axis=0)  - self.trainer_config['tolerance'] > loss_test_value * self.maximize

                self.loss_test_log.append(loss_test_value)

                RMSE_train_value, loss_train_value = v_monitor_loss_test(self.state.params, self.state, data_train)
                self.train_log.append(loss_train_value)
                RMSE_val_value, loss_val_value = v_monitor_loss_test(self.state.params, self.state, data_val)
                self.val_log.append(loss_val_value)

                # Update best models
                self.net_best, self.it_best, self.counter = v_store_best(update, self.state.params, jnp.ones(self.ensemble_size) * it, self.net_best, self.it_best, self.counter)
                self.state_best = self.state.replace(params=self.net_best)
                
                # Update LRs
                decay = jnp.array(self.trainer_config['patience']) < self.counter
                decay = ~finalized * decay

                self.lr_net, self.counter = v_decay_step(decay, self.lr_net, self.counter, self.trainer_config['decay_factor'])
                self.state.opt_state[0].hyperparams['learning_rate'] = self.lr_net

                # Reset models with decay
                self.net = v_restore_best(decay, self.state.params, self.net_best)
                self.state = self.state.replace(params=self.net)
                # Mark finalized trainings
                finalized = jnp.array(self.lr_net) < self.trainer_config['init_lr_net'] * self.trainer_config['decay_factor']**self.trainer_config['decay_steps']

                best_test_RMSE, best_test_loss = v_monitor_loss_test(self.state_best.params, self.state_best, data_val)
                pbar.set_postfix({'Min/Max loss': f'{RMSE_value.min()}"/"{RMSE_value.max()}', 'Min/Max test loss': f'{RMSE_test_value.min()}"/"{RMSE_test_value.max()}', 'Min/Max best test loss': f'{best_test_RMSE.min()}"/"{best_test_RMSE.max()}'})
                print(self.it_best)
                print(self.counter)
                print(self.lr_net)
                print(finalized)

                if finalized.all():
                    break
    
        # set to best params
        self.state_best = self.state.replace(params=self.net_best)
        self.state = self.state.replace(params=self.net_best)

    # Evaluates predictions at test points  
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        normalize = vmap(lambda x, mu, std: (x-mu)/std, in_axes=(0,0,0))
        denormalize = vmap(lambda x, mu, std: x*std + mu, in_axes=(0,0,0))

        x = jnp.tile(x[jnp.newaxis,:,:], (self.ensemble_size, 1, 1))
        inputs = normalize(x, self.mu_X, self.sigma_X)
        
        # net_forward_batched = vmap(self.net_forward_test, (None, None, None, 0))
        samples = vmap(self.net_forward_test, (0, 0, 0))(self.state_best.params, self.state_best, inputs)
        samples = denormalize(samples, self.mu_y, self.sigma_y)
        
        return samples
    
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def predict(self, x):
        # accepts and returns un-normalized data
        samples = self.posterior(x)
        return samples.mean(0).reshape(-1), samples.std(0) 
    
    def score(self, x, y):
        y_pred  = self.predict(x)
        return mean_squared_error(y, y_pred, squared=False), r2_score(y, y_pred)

    def v_mean_squared_error(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)        
        squared_diff = (y_pred - y_true) ** 2
        mse = jnp.mean(squared_diff, axis=1)
        rmse = jnp.sqrt(mse)
        return rmse

    def v_r2_score(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)
        y_mean = jnp.mean(y_true, axis=1)
        total_ss = jnp.sum((y_true - y_mean[:, None]) ** 2, axis=1)
        residual_ss = jnp.sum((y_pred - y_true) ** 2, axis=1)
        r2_score = 1 - (residual_ss / total_ss)        
        return r2_score
    
    def v_l2_loss(self):
        v_l2_regularization = vmap(self.l2_regularization, in_axes = (0, None))
        return v_l2_regularization(self.state.params, 1)

    def v_score(self, x, y):
        y_pred = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class EnsemblePartialPhysics(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, equation_config, seed=1):
        
        # Load configs
        self.model_config = model_config
        self.equation_config = equation_config

        self.parameters = equation_config['parameter_values'].keys()
        self.fp = equation_config['fp']
        
        if 'seed' in model_config.keys():
            self.seed = model_config['seed']
        else:
            self.seed = seed
            
        self.equation = equation_config['type']        
        self.fa_input = jnp.array(equation_config['fa_input'])
        self.ensemble_size = self.model_config['ensemble_size']

        parameters = ', '.join(self.parameters)
        inputs = ', '.join(equation_config['input_variables'])
        fp_str = self.equation_config['type'].replace("fp", self.equation_config['fp'])

        a = symbols(parameters)
        if not isinstance(a, tuple):
            a = (a)
        x = symbols(inputs)
        if not isinstance(x, tuple):
            x = (x)
        fp = sympify(fp_str)

        self.fp_numeric = lambdify((*a, *x), fp, modules="numpy")

    def loss(self, params, X, y):
        return np.mean((self.fp_numeric(*params, *[X[:,i] for i in range(X.shape[1])]) - y)**2)

    def fit(self, X, y):
        np.random.seed(self.seed)
        orandom.seed(self.seed)

        if 'initial_guess' in self.equation_config.keys():
            self.params = np.random.normal(size=(self.ensemble_size, len(self.parameters)))
            self.params = np.array(list(self.equation_config['uncertainty'].values())).reshape(1, -1) * self.params + np.array(list(self.equation_config['initial_guess'].values())).reshape(1, -1)
        else:
            self.params = np.random.uniform(size=(self.ensemble_size, len(self.parameters)), low=-10, high=10)   
        
        def loss_fixed(params):
            return self.loss(params, X, y)
        
        self.params_best = np.zeros((self.ensemble_size, len(self.parameters)))
        self.results = []
        
        for i in range(self.ensemble_size):
            res = minimize(loss_fixed, self.params[i], method='L-BFGS-B')
            self.params_best[i] = res.x
            self.results.append(res)
        
        self.it_best = [res['nit'] for res in self.results]
        
    # Evaluates predictions at test points  
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        x = [x[:,i].reshape(1, -1) for i in range(x.shape[1])]
        params = [np.array(self.params_best[:,i]).reshape(-1,1) for i in range(len(self.parameters))]
        return self.fp_numeric(*params, *x)

    def predict(self, x):
        samples = self.posterior(x)
        return samples.mean(0).reshape(-1), samples.std(0) 
    
    def score(self, x, y):
        y_pred,  *_  = self.predict(x)
        return mean_squared_error(y, y_pred, squared=False), r2_score(y, y_pred)

    def v_mean_squared_error(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)        
        squared_diff = (y_pred - y_true) ** 2
        mse = jnp.mean(squared_diff, axis=1)
        rmse = jnp.sqrt(mse)
        return rmse

    def v_r2_score(self, y_true, y_pred):
        y_true = jnp.broadcast_to(y_true, y_pred.shape)
        y_mean = jnp.mean(y_true, axis=1)
        total_ss = jnp.sum((y_true - y_mean[:, None]) ** 2, axis=1)
        residual_ss = jnp.sum((y_pred - y_true) ** 2, axis=1)
        r2_score = 1 - (residual_ss / total_ss)        
        return r2_score
    
    def v_l2_loss(self):
        v_l2_regularization = np.zeros(self.ensemble_size)
        return v_l2_regularization

    def v_score(self, x, y):
        y_pred = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class LearningRateSchedule:
    def __init__(self, initial_lr):
        self.lr = initial_lr

    def get_lr(self):
        return self.lr

    def set_lr(self, new_lr):
        self.lr = new_lr

    def __call__(self):
        return self.lr  # This callable returns the current learning rate
