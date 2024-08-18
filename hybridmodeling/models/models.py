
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
from jax.example_libraries.optimizers import optimizer, make_schedule, l2_norm
from jax.lax import cond
from jax.numpy import sin, cos, exp
import jax_metrics as jm

from .building_blocks import MLP, MLPDropout, create_network #, RespirationModel

from sklearn.metrics import r2_score, mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
from hybridmodeling.datasets.loaders import CustomBootstrapLoader
from flax.training import train_state

from tqdm import trange
import optax

from flax.training import train_state
from typing import Any

class TrainState(train_state.TrainState):
    batch_stats: Any

class EnsembleHybridJNN(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, equation_config, seed=1):

        self.model_config = model_config
        self.trainer_config = trainer_config
        self.equation_config = equation_config
        self.parameters = equation_config['parameter_values'].keys()
        self.fp = equation_config['fp']
        self.normalize = False
        
        for i in range(10):
            self.fp = self.fp.replace(f"x{i}", f"x[{i}]")
        
        if equation_config['type'] == 'fp / fa':
            self.model_config['final_nonlin'] = True

        if equation_config['type'] == 'fa':
            self.normalize = True

        self.model_config['layers'][0] = len(self.equation_config['fa_input'])
        self.equation = equation_config['type']
        
        self.fa_input = jnp.array(equation_config['fa_input'])
        self.seed = seed

        self.layers = self.model_config['layers']
        self.final_nonlin = self.model_config['final_nonlin']
        self.p = self.model_config['dropout_p']
        self.weight_decay = self.trainer_config['weight_decay']
        self.split = self.trainer_config['split']
        self.ensemble_size = self.model_config['ensemble_size']
        self.iterations = self.trainer_config['iterations']
        
        
        self.hybrid_model, self.init, self.apply, self.apply_eval = create_network(self.equation_config, self.model_config)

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

    def net_forward(self, net, params, inputs, p, rng_key):
        x = inputs
        locals().update({param: params[i] for i, param in enumerate(self.parameters)})
        fa = self.apply(net, inputs[self.fa_input], p, rng_key)
        fp = eval(self.fp)
#        equation_with_g = self.equation.replace("g(X)", "net_val")
        return eval(self.equation)

    def net_forward_test(self, net, params, inputs):
        x = inputs
        locals().update({param: params[i] for i, param in enumerate(self.parameters)})
#        net_val = self.apply_eval(net, inputs[self.net_input])
#        equation_with_g = self.equation.replace("g(X)", "net_val")
        fa = self.apply_eval(net, inputs[self.fa_input])
        fp = eval(self.fp)
        return eval(self.equation), params

    def loss(self, net, params, batch, p, rng_key):
        inputs, targets = batch
        # Compute forward pass
        outputs = vmap(self.net_forward, (None, None, 0, None, None))(net, params, inputs, p, rng_key)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2)
        return loss

    def monitor_loss(self, net, params, batch, p, rng_key):
        loss_value = self.loss(net, params, batch, p, rng_key)
        return loss_value
        
    def monitor_loss_test(self, net, params, batch):
        inputs, targets = batch
        outputs, _ = vmap(self.net_forward_test, (None, None, 0))(net, params, inputs)
        loss = jnp.mean((targets - outputs)**2)
        return loss
    
    # Define the update step
    #@partial(jit, static_argnums=(0,))
    def step(self, i, net, params, opt_state_net, opt_state_params, batch, p, rng_key):
        grads_net = jax.grad(self.loss, argnums=0)(net, params, batch, p, rng_key)
        grads_params = jax.grad(self.loss, argnums=1)(net, params, batch, p, rng_key)
        updates_net, opt_state_net = self.optimizer_net.update(grads_net, opt_state_net, net)
        updates_params, opt_state_params = self.optimizer_params.update(grads_params, opt_state_params, params)
        
        net = optax.apply_updates(net, updates_net)
        params = optax.apply_updates(params, updates_params)
        
        return net, params, opt_state_net, opt_state_params
    
    def update_weights(self, net, params, net_best, params_best):
        return net, params
        
    def keep_weights(self, net, params, net_best, params_best):
        return net_best, params_best
    
    def early_stopping(self, update, net, params, net_best, params_best):
        return jax.lax.cond(update, self.update_weights, self.keep_weights, net, params, net_best, params_best)
    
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
    
        #self.init, self.apply, self.apply_eval = MLPDropout(self.layers, self.final_nonlin)
        # Random keys
        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        # Initialize
        self.net = vmap(self.init)(keys_1)
        self.params = jax.random.uniform(k2,(self.ensemble_size, len(self.parameters)), minval=-10, maxval=10)
        
        
        schedule_net = optax.exponential_decay(init_value=self.trainer_config['init_lr_net'], transition_steps=self.trainer_config['transition_steps_net'], decay_rate=self.trainer_config['decay_rate_net'])
        self.optimizer_net = optax.chain(
                            #optax.clip(1.0),
                            optax.adamw(learning_rate=schedule_net,
                                        weight_decay=self.trainer_config['weight_decay'],
                                        ),
                            )
        self.opt_state_net = vmap(self.optimizer_net.init)(self.net)

        schedule_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_params'], transition_steps=self.trainer_config['transition_steps_params'], decay_rate=self.trainer_config['decay_rate_params'])
        self.optimizer_params = optax.chain(
                            #optax.clip(1.0),
                            optax.adamw(learning_rate=schedule_params,
                                        weight_decay=0)
                            )

        self.opt_state_params = vmap(self.optimizer_params.init)(self.params)


        # Potentially reformat y
        if len(y.shape) == 1:
            y = y[:,None]
        X, y = jnp.array(X), jnp.array(y)
        
        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        
        dataset = CustomBootstrapLoader(X, y, self.trainer_config['batch_size'], self.ensemble_size, split=self.split, rng_key=rng_key_loader, normalize=self.normalize)
        self.net_best = self.net
        self.params_best = self.params
        
        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        # Define vectorized SGD step across the entire ensemble
        # jitted
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0, 0, 0, 0, None, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, 0, None, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0, 0)))
        v_early_stopping = vmap(self.early_stopping, in_axes = (0, 0, 0, 0, 0))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.net, self.params, self.opt_state_net, self.opt_state_params = v_step(it, self.net,
                                                                                self.params,
                                                                                self.opt_state_net, 
                                                                                self.opt_state_params, 
                                                                                batch, 
                                                                                self.p, 
                                                                                jnp.array(rng_keys))

            # Logger
            if it % 100 == 0:
                self.params_log.append(self.params)
                loss_value = v_monitor_loss(self.net, self.params, batch, self.p, jnp.array(rng_keys))
                self.loss_log.append(loss_value)
                
                # Do we need to normalize?
                loss_test_value = v_monitor_loss_test(self.net, self.params, data_val)
                update = jnp.array(self.loss_test_log).min(axis=0) > loss_test_value
                self.loss_test_log.append(loss_test_value)

                loss_train_value = v_monitor_loss_test(self.net, self.params, data_train)
                self.train_log.append(loss_train_value)
                loss_val_value = v_monitor_loss_test(self.net, self.params, data_val)
                self.val_log.append(loss_val_value)

                self.net_best, self.params_best = v_early_stopping(update, self.net, self.params, self.net_best, self.params_best)
            
                best_test_loss = v_monitor_loss_test(self.net_best, self.params_best, data_val)
                pbar.set_postfix({'Max loss': loss_value.max(), 'Max test loss': loss_test_value.max(), 'Best test loss': best_test_loss.max()})
                    

    # Evaluates predictions at test points  
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        normalize = vmap(lambda x, mu, std: (x-mu)/std, in_axes=(0,0,0))
        denormalize = vmap(lambda x, mu, std: x*std + mu, in_axes=(0,0,0))

        x = jnp.tile(x[jnp.newaxis,:,:], (self.ensemble_size, 1, 1))
        inputs = normalize(x, self.mu_X, self.sigma_X)
        
        net_forward_batched = vmap(self.net_forward_test, (None, None, 0))
        samples, samples_params = vmap(net_forward_batched, (0, 0, 0))(self.net_best, self.params_best, inputs)
        samples = denormalize(samples, self.mu_y, self.sigma_y)
        
        
        return samples, samples_params
    
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def predict(self, x):
        # accepts and returns un-normalized data
        samples, samples_params = self.posterior(x)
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

    def v_score(self, x, y):
        y_pred,  *_  = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class EnsembleHybridJNNFLX(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, equation_config, seed=1):
        
        self.model_config = model_config
        self.trainer_config = trainer_config
        self.equation_config = equation_config
        self.parameters = equation_config['parameter_values'].keys()
        self.fp = equation_config['fp']
        for i in range(10):
            self.fp = self.fp.replace(f"x{i}", f"x[{i}]")
            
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
        self.weight_decay = self.trainer_config['weight_decay']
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

    def l2_regularization(self, params, weight_decay):
        return 0.5 * weight_decay * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(params))

    def loss(self, net_params, params, state, batch):
        inputs, targets = batch
        # Compute forward pass
        outputs, updated_states = self.net_forward(net_params, params, state, inputs)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2)
        return loss, updated_states

    def monitor_loss(self, net_params, params, state, batch):
        RMSE_value, _ = self.loss(net_params, params, state, batch)
        loss_value = RMSE_value + self.l2_regularization(params, self.weight_decay)
        return RMSE_value, loss_value
        
    def monitor_loss_test(self, net_params, params, state, batch):
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, params, state, inputs)
        RMSE_value = jnp.mean((targets - outputs)**2)
        loss_value = RMSE_value + self.l2_regularization(params, self.weight_decay)
        return RMSE_value, loss_value
    
    # Define the update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, state, params, opt_state_params, batch):
        # Compute gradient
        (l, updated_state), grads_net = jax.value_and_grad(self.loss, argnums=0, has_aux=True)(state.params, params, state, batch)
        _ , grads_params = jax.value_and_grad(self.loss, argnums=1, has_aux=True)(state.params, params, state, batch)
        
        # Update the weights
        state = state.apply_gradients(grads=grads_net)
        state = state.replace(batch_stats=updated_state['batch_stats'])
        updates_params, opt_state_params = self.optimizer_params.update(grads_params, opt_state_params, params)
        params = optax.apply_updates(params, updates_params)
                
        return state, params, opt_state_params
    
    def update_weights(self, net, params, net_best, params_best):
        return net, params
        
    def keep_weights(self, net, params, net_best, params_best):
        return net_best, params_best
    
    def early_stopping(self, update, net, params, net_best, params_best):
        return jax.lax.cond(update, self.update_weights, self.keep_weights, net, params, net_best, params_best)
    
    def batch_normalize(self, data_val, norm_const):
        X, y = data_val

        (mu_X, sigma_X), (mu_y, sigma_y) = norm_const
        X = (X - mu_X)/sigma_X
        y = (y - mu_y)/sigma_y
        
        return [X, y]
        
    # Optimize parameters in a loop
    def fit(self, X, y):
        breakpoint()
        rng_key=random.PRNGKey(self.seed)
        nIter = self.iterations
    
        #self.init, self.apply, self.apply_eval = MLPDropout(self.layers, self.final_nonlin)
        # Random keys
        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        test_input = jnp.ones(X[:,self.fa_input].shape)
        # Initialize
        self.net = vmap(self.init_net, in_axes=(0, None, None))(keys_1,test_input,True)
        
        # Split variables into params and batch_stats
        self.net_params = self.net['params']
        self.net_batch_stats = self.net['batch_stats']
        
        schedule_net_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_net'], transition_steps=self.trainer_config['transition_steps_net'], decay_rate=self.trainer_config['decay_rate_net'])
        self.optimizer_net_params = optax.chain(
                            #optax.clip(1.0),
                            optax.adamw(learning_rate=schedule_net_params,
                                        weight_decay=self.trainer_config['weight_decay'],
                                        ),
                            )
        self.state = vmap(lambda params, batch_stats: TrainState.create(apply_fn=self.apply_net, params=params, batch_stats=batch_stats, tx=self.optimizer_net_params))(self.net_params, self.net_batch_stats)        
        
        # if there is the key initial_guess in self.equation_config, then sample from a gaussian distribution around these values
        if 'initial_guess' in self.equation_config.keys():
            self.params = jax.random.normal(k2,(self.ensemble_size, len(self.parameters)))
            self.params = 0.01 * self.params + 2.4
        else:
            self.params = jax.random.uniform(k2,(self.ensemble_size, len(self.parameters)), minval=-10, maxval=10)
             
        schedule_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_params'], transition_steps=self.trainer_config['transition_steps_params'], decay_rate=self.trainer_config['decay_rate_params'])
        
        #if self.trainer_config['optimizer'] == 'sgd':
        self.optimizer_params = optax.chain(
                                optax.clip(1.0),
                                optax.sgd(learning_rate=schedule_params)
                                )
        #else:
        #self.optimizer_params = optax.chain(
        #                    optax.adamw(learning_rate=schedule_params,
        #                                weight_decay=0)
        #                    )
        
        self.opt_state_params = vmap(self.optimizer_params.init)(self.params)
        # Potentially reformat y
        if len(y.shape) == 1:
            y = y[:,None]
        X, y = jnp.array(X), jnp.array(y)
        
        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        
        dataset = CustomBootstrapLoader(X, y, self.trainer_config['batch_size'], self.ensemble_size, split=self.split, rng_key=rng_key_loader)
        self.net_best = copy.deepcopy(self.net_params)
        self.params_best = self.params
        
        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        # Define vectorized SGD step across the entire ensemble
        # jitted
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0, 0, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, 0, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0, 0, 0)))
        v_early_stopping = vmap(self.early_stopping, in_axes = (0, 0, 0, 0, 0))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))
        
        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.state, self.params, self.opt_state_params = v_step(it,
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
                update = jnp.array(self.loss_test_log).min(axis=0) > loss_test_value
                self.loss_test_log.append(loss_test_value)

                RMSE_train_value, loss_train_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_train)
                self.train_log.append(loss_train_value)
                RMSE_val_value, loss_val_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_val)
                self.val_log.append(loss_val_value)

                self.net_best, self.params_best = v_early_stopping(update, self.state.params, self.params, self.net_best, self.params_best)
                self.state_best = self.state.replace(params=self.net_best)
                    #jax.debug.breakpoint()
                    #jax.debug.print('current parameter and spread: {x} + {y}', x=self.params.mean(axis=0)[0], y=self.params.std(axis=0)[0])
                    #jax.debug.print('best parameter and spread: {x} + {y}', x=self.params_best.mean(axis=0)[0], y=self.params_best.std(axis=0)[0])

                best_test_RMSE, best_test_loss = v_monitor_loss_test(self.state_best.params, self.params_best, self.state_best, data_val)
                pbar.set_postfix({'Min/Max loss': f'{RMSE_value.min()}"/"{RMSE_value.max()}', 'Min/Max test loss': f'{RMSE_test_value.min()}"/"{RMSE_test_value.max()}', 'Min/Max best test loss': f'{best_test_RMSE.min()}"/"{best_test_RMSE.max()}'})
                print(np.mean(self.params_best, axis=0))
    
        # set to best params
        self.state_best = self.state.replace(params=self.net_best)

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
        samples, samples_params = self.posterior(x)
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
        v_l2_regularization = vmap(self.l2_regularization, in_axes = (0, None))
        return v_l2_regularization(self.params_best, 1)

    def v_score(self, x, y):
        y_pred = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class EnsembleHybridJNNFLX2(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, equation_config, seed=1):

        self.model_config = model_config
        self.trainer_config = trainer_config
        self.equation_config = equation_config
        self.parameters = equation_config['parameter_values'].keys()
        self.fp = equation_config['fp']
        for i in range(10):
            self.fp = self.fp.replace(f"x{i}", f"x[{i}]")
            
        self.model_config['layers'][0] = len(self.equation_config['fa_input'])
        self.equation = equation_config['type'] #'fa' #
        
        self.fa_input = jnp.array(equation_config['fa_input'])
        self.seed = seed

        self.layers = self.model_config['layers']
        self.final_nonlin = self.model_config['final_nonlin']
        self.p = self.model_config['dropout_p']
        self.weight_decay = self.trainer_config['weight_decay']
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
        fa_outputs, updated_states = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats},
        x=inputs[:,self.fa_input], train=True, mutable=['batch_stats'])
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(fa_outputs, params, inputs)
        #outputs = fa_outputs
        return outputs, updated_states
        
    def net_forward_test(self, net_params, params, state, inputs):
        fa_outputs = self.state.apply_fn({'params': net_params, 'batch_stats': state.batch_stats},
        x=inputs[:,self.fa_input], train=False)
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(fa_outputs, params, inputs)
        #outputs = fa_outputs
        return outputs

    def loss(self, net_params, params, state, batch):
        inputs, targets = batch
        # Compute forward pass
        outputs, updated_states = self.net_forward(net_params, params, state, inputs)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2)
        return loss, updated_states

    def loss_params(self, params, net_params, state_net, batch):
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, params, state_net, inputs)
        loss = jnp.mean((targets - outputs)**2)
        return loss

    def monitor_loss(self, net_params, params, state, batch):
        loss_value, _ = self.loss(net_params, params, state, batch)
        return loss_value
        
    def monitor_loss_test(self, net_params, params, state, batch):
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, params, state, inputs)
        loss = jnp.mean((targets - outputs)**2)
        return loss
    
    # Define the update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, state, params, opt_state_params, batch):
        # Compute gradient
        (l, updated_state), grads_net = jax.value_and_grad(self.loss, argnums=0, has_aux=True)(state.params, params, state, batch)
        #(value, _) , grads_params = jax.value_and_grad(self.loss, argnums=0, has_aux=True)(state.params, params, state, batch)
        value_and_grad = optax.value_and_grad_from_state(self.loss_params)
        
        (value, _) , grads_params = value_and_grad(params, state=opt_state_params, net_params=state.params, state_net=state, batch=batch)
        
        # Update the weights
        state = state.apply_gradients(grads=grads_net)
        state = state.replace(batch_stats=updated_state['batch_stats'])
        updates_params, opt_state_params = self.optimizer_params.update(grads_params, opt_state_params, value=value, grad=grads_params, value_fn=self.loss_params, net_params=state.params, state_net=state, batch=batch)
        params = optax.apply_updates(params, updates_params)
                
        return state, params, opt_state_params
    
    def update_weights(self, net, params, net_best, params_best):
        return net, params
        
    def keep_weights(self, net, params, net_best, params_best):
        return net_best, params_best
    
    def early_stopping(self, update, net, params, net_best, params_best):
        return jax.lax.cond(update, self.update_weights, self.keep_weights, net, params, net_best, params_best)
    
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
    
        #self.init, self.apply, self.apply_eval = MLPDropout(self.layers, self.final_nonlin)
        # Random keys
        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        # input shape are all dimensions of X besides the batch dimension
        input_shape = X.shape[1:]
        # Initialize
        self.net = vmap(self.init_net, in_axes=(0, None, None))(keys_1,input_shape,True)
        
        # Split variables into params and batch_stats
        self.net_params = self.net['params']
        self.net_batch_stats = self.net['batch_stats']
        
        schedule_net_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_net'], transition_steps=self.trainer_config['transition_steps_net'], decay_rate=self.trainer_config['decay_rate_net'])
        self.optimizer_net_params = optax.chain(
                            #optax.clip(1.0),
                            optax.adamw(learning_rate=schedule_net_params,
                                        weight_decay=self.trainer_config['weight_decay'],
                                        ),
                            )
        self.state = vmap(lambda params, batch_stats: TrainState.create(apply_fn=self.apply_net, params=params, batch_stats=batch_stats, tx=self.optimizer_net_params))(self.net_params, self.net_batch_stats)        
        
        self.params = jax.random.uniform(k2,(self.ensemble_size, len(self.parameters)), minval=-10, maxval=10)        
        schedule_params = optax.exponential_decay(init_value=self.trainer_config['init_lr_params'], transition_steps=self.trainer_config['transition_steps_params'], decay_rate=self.trainer_config['decay_rate_params'])

        self.optimizer_params = optax.chain(
                            #optax.clip(1.0),
                            optax.lbfgs(learning_rate=schedule_params)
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
        
        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        # Define vectorized SGD step across the entire ensemble
        # jitted
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0, 0, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, 0, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0, 0, 0)))
        v_early_stopping = vmap(self.early_stopping, in_axes = (0, 0, 0, 0, 0))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.state, self.params, self.opt_state_params = v_step(it,
                                                                    self.state,
                                                                    self.params,
                                                                    self.opt_state_params, 
                                                                    batch)

            # Logger
            if it % 100 == 0:
                self.params_log.append(self.params)
                loss_value = v_monitor_loss(self.state.params, self.params, self.state, batch)
                self.loss_log.append(loss_value)
                
                # Do we need to normalize?
                loss_test_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_val)
                update = jnp.array(self.loss_test_log).min(axis=0) > loss_test_value
                self.loss_test_log.append(loss_test_value)

                loss_train_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_train)
                self.train_log.append(loss_train_value)
                loss_val_value = v_monitor_loss_test(self.state.params, self.params, self.state, data_val)
                self.val_log.append(loss_val_value)

                self.net_best, self.params_best = v_early_stopping(update, self.state.params, self.params, self.net_best, self.params_best)
                self.state_best = self.state.replace(params=self.net_best)
                best_test_loss = v_monitor_loss_test(self.state_best.params, self.params_best, self.state_best, data_val)
                pbar.set_postfix({'Max loss': loss_value.max(), 'Max test loss': loss_test_value.max(), 'Best test loss': best_test_loss.max()})
                
        # set to best params
        self.state_best = self.state.replace(params=self.net_best)


    # Evaluates predictions at test points  
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        normalize = vmap(lambda x, mu, std: (x-mu)/std, in_axes=(0,0,0))
        denormalize = vmap(lambda x, mu, std: x*std + mu, in_axes=(0,0,0))

        x = jnp.tile(x[jnp.newaxis,:,:], (self.ensemble_size, 1, 1))
        inputs = normalize(x, self.mu_X, self.sigma_X)
        
        net_forward_batched = vmap(self.net_forward_test, (None, None, 0))
        samples, samples_params = vmap(net_forward_batched, (0, 0, 0))(self.state_best, self.params_best, inputs)
        samples = denormalize(samples, self.mu_y, self.sigma_y)
        
        
        return samples, samples_params
    
    #@partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def predict(self, x):
        # accepts and returns un-normalized data
        samples, samples_params = self.posterior(x)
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

    def v_score(self, x, y):
        y_pred,  *_  = self.posterior(x)
        return self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)


class EnsembleJNN(BaseEstimator, RegressorMixin):
    def __init__(self,  model_config, trainer_config, seed=1):

        self.model_config = model_config
        self.trainer_config = trainer_config
        self.seed = seed

        self.layers = self.model_config['layers']
        self.final_nonlin = self.model_config['final_nonlin']
        self.p = self.model_config['dropout_p']
        self.weight_decay = self.trainer_config['weight_decay']
        self.split = self.trainer_config['split']
        self.ensemble_size = self.model_config['ensemble_size']
        if 'iterations' in self.trainer_config.keys():
            self.iterations = self.trainer_config['iterations']
        else:
            self.iterations = 4000
        
        # Logger
        self.itercount = itertools.count()
        self.loss_log = []
        self.train_log = []
        self.val_log = []
        self.loss_test_log = [jnp.array(self.ensemble_size*[jnp.inf])]
        
    # Define the forward pass
    def net_forward(self, params, inputs, p, rng_key):
        Y_pred = self.apply(params, inputs, p, rng_key)
        return Y_pred

    def net_forward_test(self, params, inputs):
        Y_pred = self.apply_eval(params, inputs)
        return Y_pred

    def loss(self, params, batch, p, rng_key):
        inputs, targets = batch
        # Compute forward pass
        outputs = vmap(self.net_forward, (None, 0, None, None))(params, inputs, p, rng_key)
        # Compute loss
        loss = jnp.mean((targets - outputs)**2)
        return loss

    def monitor_loss(self, params, batch, p, rng_key):
        loss_value = self.loss(params, batch, p, rng_key)
        return loss_value
        
    def monitor_loss_test(self, params, batch):
        inputs, targets = batch
        outputs = vmap(self.net_forward_test, (None, 0))(params, inputs)
        loss = jnp.mean((targets - outputs)**2)
        return loss
    
    # Define the update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, params, opt_state, batch, p, rng_key):
        grads = jax.grad(self.loss, argnums=0)(params, batch, p, rng_key)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        
        params = optax.apply_updates(params, updates)
        
        return params, opt_state
    
    def update_weights(self, params, params_best):
        return params
        
    def keep_weights(self, params, params_best):
        return params_best
    
    def early_stopping(self, update, params, params_best):
        return jax.lax.cond(update, self.update_weights, self.keep_weights, params, params_best)
    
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
        
        self.init, self.apply, self.apply_eval = MLPDropout(self.layers, self.final_nonlin)
        
        # Random keys
        rng_key1, rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, k2, = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)
        
        # Initialize
        self.params = vmap(self.init)(keys_1)
        schedule = optax.exponential_decay(init_value=0.01, transition_steps=500, decay_rate=0.95)
        self.optimizer = optax.chain(
                            #optax.clip(1.0),
                            optax.adamw(learning_rate=schedule,
                                        weight_decay=self.weight_decay,
                                        ))
        self.opt_state = vmap(self.optimizer.init)(self.params)

        # Potentially reformat y
        if len(y.shape) == 1:
            y = y[:,None]
        X, y = jnp.array(X), jnp.array(y)
        
        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        
        dataset = CustomBootstrapLoader(X, y, 256, self.ensemble_size, split=self.split, rng_key=rng_key_loader)
        self.params_best = self.params

        data = iter(dataset)
        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const
        
        pbar = trange(nIter)
        # Define vectorized SGD step across the entire ensemble
        # jitted
        v_step = jit(vmap(self.step, in_axes = (None, 0, 0, 0, None, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes = (0, 0, None, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes = (0, 0)))
        v_early_stopping = vmap(self.early_stopping, in_axes = (0, 0, 0))
        v_batch_normalize = vmap(self.batch_normalize, in_axes = (0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *rng_keys = random.split(rng_key, self.ensemble_size+1)
            batch = next(data)
            self.params, self.opt_state = v_step(it, self.params,  
                                                    self.opt_state, 
                                                    batch, 
                                                    self.p, 
                                                    jnp.array(rng_keys))
            # Logger
            if it % 100 == 0:
                loss_value = v_monitor_loss(self.params, batch, self.p, jnp.array(rng_keys))
                self.loss_log.append(loss_value)
                
                # Do we need to normalize?
                loss_test_value = v_monitor_loss_test(self.params, data_val)
                update = jnp.array(self.loss_test_log).min(axis=0) > loss_test_value
                self.loss_test_log.append(loss_test_value)

                loss_train_value = v_monitor_loss_test(self.params, data_train)
                self.train_log.append(loss_train_value)
                loss_val_value = v_monitor_loss_test(self.params, data_val)
                self.val_log.append(loss_val_value)

                self.params_best = v_early_stopping(update, self.params, self.params_best)
                best_test_loss = v_monitor_loss_test(self.params_best, data_val)
                pbar.set_postfix({'Max loss': loss_value.max(), 'Max test loss': loss_test_value.max(), 'Best test loss': best_test_loss.max()})
                self.params_log.append(self.params_best)
                

    # Evaluates predictions at test points  
    @partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def posterior(self, x):
        normalize = vmap(lambda x, mu, std: (x-mu)/std, in_axes=(0,0,0))
        denormalize = vmap(lambda x, mu, std: x*std + mu, in_axes=(0,0,0))
        x = jnp.tile(x[jnp.newaxis,:,:], (self.ensemble_size, 1, 1))
        inputs = normalize(x, self.mu_X, self.sigma_X)
        
        samples = vmap(self.net_forward_test, (0, 0, 0))(self.net_best, self.params_best, inputs)
        samples = denormalize(samples, self.mu_y, self.sigma_y)
        
        return samples
    
    @partial(jit, static_argnums=(0,), device=jax.devices("cpu")[0])
    def predict(self, x):
        # accepts and returns un-normalized data
        samples = self.posterior(x)
        return samples.mean(0)
    
    def score(self, x, y):
        y_pred = self.predict(x)
        return mean_squared_error(y, y_pred, squared=False)

