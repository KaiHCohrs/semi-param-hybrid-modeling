"""Hybrid neural network models combining physical and learned components.

This module implements ensemble-based hybrid models using JAX and Flax for
uncertainty quantification in semi-parametric modeling.
"""

import copy
from functools import partial
from typing import Any, Dict, Optional, Tuple, Union

import jax
import numpy as np
import optax
from flax.training import train_state
from jax import jit
from jax import numpy as jnp
from jax import random, vmap
from tqdm import trange

from sphm.hnn.loaders import BootstrapLoader
from sphm.sphm.hybridmodel import BaseSemiParamHybridModel, HybridEquationConfig
from sphm.utils.logging_config import get_logger

from .building_blocks import create_network

logger = get_logger(__name__)


class TrainState(train_state.TrainState):
    """Extended training state with batch statistics.

    Attributes:
        batch_stats: Batch normalization statistics
    """

    batch_stats: Any


class HybridNN(
    BaseSemiParamHybridModel
):  # pylint: disable=too-many-instance-attributes,too-many-public-methods
    """Ensemble Hybrid model using JAX Neural Networks.

    Combines physical models with learned neural network components,
    training an ensemble for uncertainty quantification.
    """

    def __init__(
        self,
        equation_config: Union[Dict[str, Any], HybridEquationConfig],
        model_config: Optional[Dict[str, Any]] = None,
        trainer_config: Optional[Dict[str, Any]] = None,
        seed: int = 1,
    ):
        """Initialize the Ensemble Hybrid JNN model."""
        super().__init__(equation_config, model_config, trainer_config, seed)

        # Parse physical equation for JAX evaluation
        self.fp = self.equation_config.fp

        # Substitute known parameter values into the physical equation
        for p, v in self.equation_config.parameter_values.items():
            if p not in self.equation_config.parameters:
                self.fp = self.fp.replace(p, str(v))

        # Replace variable names with array indexing for JAX
        for i in range(10):
            self.fp = self.fp.replace(f"x{i}", f"x[{i}]")

        # Configure final activation based on equation type
        if self.equation_config.type in ["fp / fa", "a0 / (fp + fa)"]:
            self.model_config["final_nonlin"] = True
        if getattr(self.equation_config, "constraint", None) == "positive":
            self.model_config["final_nonlin"] = True

        # Set network input dimension
        self.model_config["layers"][0] = self.equation_config.n_fa_inputs

        # Extract configuration
        self.fa_input = jnp.array(self.equation_config.fa_input)
        self.layers = self.model_config["layers"]
        self.final_nonlin = self.model_config.get("final_nonlin", False)
        self.p = self.model_config.get("dropout_p", 0.0)

        # Regularization hyperparameters
        self.l1_decay = self.trainer_config.get("l1_decay", 0.0)
        self.weight_decay = self.trainer_config.get("weight_decay", 0.0)
        self.l1_net_decay = self.trainer_config.get("l1_net_decay", 0.0)
        self.l2_net_decay = self.trainer_config.get("l2_net_decay", 0.0)

        # Training configuration
        self.split = self.trainer_config.get("split", 0.8)
        self.ensemble_size = self.model_config.get("ensemble_size", 10)
        self.iterations = self.trainer_config.get("iterations", 10000)

        # Initialize network
        self.init_net, self.apply_net = create_network(self.model_config)

        # Logger
        self.loss_log: list = []
        self.loss_test_log: list = [jnp.array(self.ensemble_size * [jnp.inf])]
        self.params_log: list = []
        self.train_log: list = []
        self.val_log: list = []

        # Attributes set during fit
        self.rng_key_fit: Optional[Any] = None
        self.state: Optional[Any] = None
        self.params: Optional[Any] = None
        self.optimizer_params: Optional[Any] = None
        self.opt_state_params: Optional[Any] = None
        self.norm_const: Optional[Any] = None
        self.mu_X: Optional[Any] = None  # pylint: disable=invalid-name
        self.sigma_X: Optional[Any] = None  # pylint: disable=invalid-name
        self.mu_y: Optional[Any] = None
        self.sigma_y: Optional[Any] = None
        self.net_best: Optional[Any] = None
        self.params_best: Optional[Any] = None
        self.it_best: Optional[Any] = None
        self.counter: Optional[Any] = None
        self.lr_net: Optional[Any] = None
        self.lr_params: Optional[Any] = None
        self.maximize: Optional[int] = None
        self.state_best: Optional[Any] = None

    def apply_hybrid(self, fa_output, params, inputs):
        """Combine physical and learned components according to equation type."""

        # Create namespace with parameters and variables for eval
        namespace = {
            param: params[i] for i, param in enumerate(self.equation_config.parameters)
        }
        namespace["x"] = inputs
        namespace["fa"] = fa_output

        # Evaluate physical component
        fp = eval(self.fp, {"__builtins__": {}}, namespace)  # pylint: disable=eval-used
        namespace["fp"] = fp

        # Evaluate hybrid equation
        return eval(
            self.equation_config.type, {"__builtins__": {}}, namespace
        )  # pylint: disable=eval-used

    def net_forward(self, net_params, params, state, inputs):
        """Forward pass during training."""
        fa_outputs, updated_states = self.state.apply_fn(
            {"params": net_params, "batch_stats": state.batch_stats},
            x=inputs[:, self.fa_input],
            train=True,
            mutable=["batch_stats"],
        )
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(
            fa_outputs, params, inputs
        )
        return outputs, updated_states

    def net_forward_test(self, net_params, params, state, inputs):
        """Forward pass during evaluation."""
        fa_outputs = self.state.apply_fn(
            {"params": net_params, "batch_stats": state.batch_stats},
            x=inputs[:, self.fa_input],
            train=False,
        )
        outputs = vmap(self.apply_hybrid, in_axes=(0, None, 0))(
            fa_outputs, params, inputs
        )
        return outputs

    def _regularization_terms(self, net_params, state, inputs):
        """Compute all regularization terms."""
        reg = 0.0

        # L1 weight regularization
        if self.l1_decay > 0:
            reg += self.l1_decay * sum(
                jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(net_params)
            )

        # L2 weight regularization
        if self.weight_decay > 0:
            reg += self.weight_decay * jnp.sqrt(
                sum(
                    jnp.sum(jnp.square(p))
                    for p in jax.tree_util.tree_leaves(net_params)
                )
            )

        # L1 output regularization
        if self.l1_net_decay > 0:
            fa_outputs = self.state.apply_fn(
                {"params": net_params, "batch_stats": state.batch_stats},
                x=inputs[:, self.fa_input],
                train=False,
            )
            reg += self.l1_net_decay * jnp.sum(jnp.abs(fa_outputs))

        # L2 output regularization
        if self.l2_net_decay > 0:
            fa_outputs = self.state.apply_fn(
                {"params": net_params, "batch_stats": state.batch_stats},
                x=inputs[:, self.fa_input],
                train=False,
            )
            reg += self.l2_net_decay * jnp.sqrt(jnp.sum(jnp.square(fa_outputs)))

        return reg

    def loss(self, net_params, params, state, batch):
        """Compute training loss."""
        inputs, targets = batch
        outputs, updated_states = self.net_forward(net_params, params, state, inputs)
        mse = jnp.mean((targets - outputs) ** 2)
        reg = self._regularization_terms(net_params, state, inputs)
        return mse + reg, updated_states

    def loss_with_fixed_net_params(self, params, net_params, all_state, batch):
        """Loss with fixed network parameters (for line search)."""
        loss_value, _ = self.loss(net_params, params, all_state, batch)
        return loss_value

    def monitor_loss(self, net_params, params, state, batch):
        """Monitor training loss, returning both MSE and total loss."""
        inputs, _ = batch
        loss_value, _ = self.loss(net_params, params, state, batch)
        reg = self._regularization_terms(net_params, state, inputs)
        mse = loss_value - reg
        return mse, loss_value

    def monitor_loss_test(self, net_params, params, state, batch):
        """Monitor test/validation loss without regularization."""
        inputs, targets = batch
        outputs = self.net_forward_test(net_params, params, state, inputs)
        mse = jnp.mean((targets - outputs) ** 2)
        return mse, mse  # Return MSE twice for consistency

    @partial(jit, static_argnums=(0,))
    def step(self, _i, state, params, opt_state_params, batch):
        """Single training step."""
        # Update network parameters
        (loss_val, updated_state), grads_net = jax.value_and_grad(
            self.loss, argnums=0, has_aux=True
        )(state.params, params, state, batch)

        state = state.apply_gradients(grads=grads_net)
        state = state.replace(batch_stats=updated_state["batch_stats"])

        # Update physical parameters
        (loss_val, _), grads_params = jax.value_and_grad(
            self.loss, argnums=1, has_aux=True
        )(state.params, params, state, batch)

        updates_params, opt_state_params = self.optimizer_params.update(
            grads_params,
            opt_state_params,
            params,
            value=loss_val,
            grad=grads_params,
            value_fn=self.loss_with_fixed_net_params,
            net_params=state.params,
            all_state=state,
            batch=batch,
        )
        params = optax.apply_updates(params, updates_params)

        return state, params, opt_state_params, grads_params

    # Functions for storing best states
    def update_best_weights(  # pylint: disable=too-many-positional-arguments
        self, net, params, it, _net_best, _params_best, _it_best, counter
    ):
        """Update best weights when validation loss improves."""
        counter = jnp.array(0, dtype=counter.dtype)
        return net, params, it, counter

    def keep_best_weights(  # pylint: disable=too-many-positional-arguments
        self, _net, _params, _it, net_best, params_best, it_best, counter
    ):
        """Keep existing best weights when no improvement."""
        counter = counter + 1
        return net_best, params_best, it_best, counter

    def store_best(  # pylint: disable=too-many-positional-arguments
        self, update, net, params, it, net_best, params_best, it_best, counter
    ):
        """Conditionally store best weights based on update flag."""
        return jax.lax.cond(
            update,
            self.update_best_weights,
            self.keep_best_weights,
            net,
            params,
            it,
            net_best,
            params_best,
            it_best,
            counter,
        )

    # Functions for reseting model upon decay
    def keep_current_weights(self, net, params, _net_best, _params_best):
        """Keep current weights without restoration."""
        return net, params

    def restore_best_weights(self, _net, _params, net_best, params_best):
        """Restore best weights from history."""
        return net_best, params_best

    def restore_best(  # pylint: disable=too-many-positional-arguments
        self, decay, net, params, net_best, params_best
    ):
        """Conditionally restore best weights based on decay flag."""
        return jax.lax.cond(
            decay,
            self.restore_best_weights,
            self.keep_current_weights,
            net,
            params,
            net_best,
            params_best,
        )

    # Functions for updating learning rates
    def update_lr(self, learning_rates, counter, decay_factor):
        """Apply learning rate decay."""
        learning_rates = learning_rates * decay_factor
        counter = jnp.array(0, dtype=counter.dtype)
        return learning_rates, counter

    def keep_lr(self, learning_rates, counter, _decay_factor):
        """Keep learning rate unchanged."""
        return learning_rates, counter

    def decay_step(self, decay, learning_rates, counter, decay_factor):
        """Conditionally decay learning rate based on decay flag."""
        return jax.lax.cond(
            decay, self.update_lr, self.keep_lr, learning_rates, counter, decay_factor
        )

    def batch_normalize(self, data_val, norm_const):
        """Normalize batch data using normalization constants."""
        x_data, y_data = data_val

        (mu_x, sigma_x), (mu_y, sigma_y) = norm_const
        x_data = (x_data - mu_x) / sigma_x
        y_data = (y_data - mu_y) / sigma_y

        return [x_data, y_data]

    # Optimize parameters in a loop
    def fit(
        self, X: np.ndarray, y: np.ndarray
    ) -> (
        "HybridNN"
    ):  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        """Fit the hybrid model to training data."""
        logger.info(
            "Starting training with ensemble_size=%d, iterations=%d",
            self.ensemble_size,
            self.iterations,
        )
        logger.info(f"Network architecture: {self.layers}")
        logger.info(f"Inferring parameters: {self.equation_config.parameters}")

        rng_key = random.PRNGKey(self.seed)
        rng_key1, _rng_key2, self.rng_key_fit = random.split(rng_key, 3)
        k1, _k2 = random.split(rng_key1, 2)
        keys_1 = random.split(k1, self.ensemble_size)

        # Initialize networks
        test_input = jnp.ones(X[:, self.fa_input].shape)
        net = vmap(self.init_net, in_axes=(0, None, None))(keys_1, test_input, True)
        net_params = net["params"]
        net_batch_stats = net["batch_stats"]

        # Setup optimizers
        schedule_net = self.trainer_config.get("init_lr_net", 1e-3)
        optimizer_net = optax.chain(
            optax.inject_hyperparams(optax.adamw)(
                learning_rate=schedule_net,
                weight_decay=self.trainer_config.get("weight_decay", 0.0),
            )
        )

        self.state = vmap(
            lambda params, batch_stats: TrainState.create(
                apply_fn=self.apply_net,
                params=params,
                batch_stats=batch_stats,
                tx=optimizer_net,
            )
        )(net_params, net_batch_stats)

        # Initialize parameters using prior distributions
        self.params = self.sample_initial_parameters(self.ensemble_size, seed=self.seed)
        self.params = jnp.array(self.params)  # Convert to JAX array

        # Setup parameter optimizer
        schedule_params = self.trainer_config.get("init_lr_params", 1e-2)
        optimizer_type = self.trainer_config.get("optimizer", "adam")

        if optimizer_type == "LBFGS":
            linesearch = optax.scale_by_backtracking_linesearch(
                max_backtracking_steps=30
            )
            self.optimizer_params = optax.lbfgs(
                learning_rate=schedule_params,
                memory_size=50,
                scale_init_precond=True,
                linesearch=linesearch,
            )
        elif optimizer_type == "adam":
            self.optimizer_params = optax.chain(
                optax.inject_hyperparams(optax.adam)(learning_rate=schedule_params),
                optax.inject_hyperparams(optax.scale_by_zoom_linesearch)(
                    max_linesearch_steps=100, initial_guess_strategy="one"
                ),
            )
        else:  # sgd
            self.optimizer_params = optax.chain(
                optax.clip(1.0),
                optax.inject_hyperparams(optax.sgd)(learning_rate=schedule_params),
            )

        self.opt_state_params = vmap(self.optimizer_params.init)(self.params)

        # Prepare data
        if len(y.shape) == 1:
            y = y[:, None]
        X, y = jnp.array(X), jnp.array(y)

        rng_key, rng_key_loader = random.split(self.rng_key_fit, 2)
        dataset = BootstrapLoader(
            X,
            y,
            self.trainer_config.get("batch_size", 32),
            self.ensemble_size,
            split=self.split,
            rng_key=rng_key_loader,
        )

        self.norm_const = dataset.norm_const
        (self.mu_X, self.sigma_X), (self.mu_y, self.sigma_y) = self.norm_const

        logger.info(
            "Data split - Train: %d samples, Val: %d samples",
            dataset.data_train[0].shape[1],
            dataset.data_val[0].shape[1],
        )
        logger.info("Initial parameter values (mean per ensemble member):")
        for i, param_name in enumerate(self.equation_config.parameters):
            logger.info(
                "  %s: %.4f ± %.4f",
                param_name,
                self.params[:, i].mean(),
                self.params[:, i].std(),
            )

        # Training loop setup
        self.net_best = copy.deepcopy(net_params)
        self.params_best = copy.deepcopy(self.params)

        self.it_best = jnp.zeros(self.ensemble_size)
        self.counter = jnp.zeros(self.ensemble_size)
        self.lr_net = jnp.ones(self.ensemble_size) * self.trainer_config["init_lr_net"]
        self.lr_params = (
            jnp.ones(self.ensemble_size) * self.trainer_config["init_lr_params"]
        )
        self.maximize = -1 if self.trainer_config["maximize"] else 1
        finalized = jnp.zeros(self.ensemble_size, dtype=bool)

        data = iter(dataset)

        logger.info("Beginning training loop...")

        pbar = trange(self.iterations)
        v_step = jit(vmap(self.step, in_axes=(None, 0, 0, 0, 0)))
        v_monitor_loss = jit(vmap(self.monitor_loss, in_axes=(0, 0, 0, 0)))
        v_monitor_loss_test = jit(vmap(self.monitor_loss_test, in_axes=(0, 0, 0, 0)))
        v_store_best = vmap(self.store_best, in_axes=(0, 0, 0, 0, 0, 0, 0, 0))
        v_restore_best = vmap(self.restore_best, in_axes=(0, 0, 0, 0, 0))
        v_decay_step = vmap(self.decay_step, in_axes=(0, 0, 0, None))
        v_batch_normalize = vmap(self.batch_normalize, in_axes=(0, 0))

        data_train = v_batch_normalize(dataset.data_train, dataset.norm_const)
        data_val = v_batch_normalize(dataset.data_val, dataset.norm_const)

        # Main training loop
        for it in pbar:
            rng_key, *_rng_keys = random.split(rng_key, self.ensemble_size + 1)
            batch = next(data)
            self.state, self.params, self.opt_state_params, _grads_params = v_step(
                it, self.state, self.params, self.opt_state_params, batch
            )

            # Log training metrics
            self.params_log.append(self.params)
            mse_train, loss_train = v_monitor_loss(
                self.state.params, self.params, self.state, batch
            )
            self.loss_log.append(loss_train)

            # Periodic validation and model updates
            if it % 10 == 0:
                mse_val, loss_val = v_monitor_loss_test(
                    self.state.params, self.params, self.state, data_val
                )

                # Check if validation loss improved
                update = (jnp.array(self.loss_test_log) * self.maximize).min(
                    axis=0
                ) - self.trainer_config["tolerance"] > loss_val * self.maximize
                self.loss_test_log.append(loss_val)

                # Log train and validation metrics
                _mse_train_full, loss_train_full = v_monitor_loss_test(
                    self.state.params, self.params, self.state, data_train
                )
                self.train_log.append(loss_train_full)
                self.val_log.append(loss_val)

                # Update best models if improved
                self.net_best, self.params_best, self.it_best, self.counter = (
                    v_store_best(
                        update,
                        self.state.params,
                        self.params,
                        jnp.ones(self.ensemble_size) * it,
                        self.net_best,
                        self.params_best,
                        self.it_best,
                        self.counter,
                    )
                )
                self.state_best = self.state.replace(params=self.net_best)

                # Log improvements
                n_improved = update.sum()
                if n_improved > 0:
                    logger.debug(
                        "Iter %d: %d/%d ensemble members improved",
                        it,
                        n_improved,
                        self.ensemble_size,
                    )

                # Learning rate decay
                decay = jnp.array(self.trainer_config["patience"]) < self.counter
                decay = ~finalized * decay

                self.lr_net, self.counter = v_decay_step(
                    decay,
                    self.lr_net,
                    self.counter,
                    self.trainer_config["decay_factor"],
                )
                self.lr_params, self.counter = v_decay_step(
                    decay,
                    self.lr_params,
                    self.counter,
                    self.trainer_config["decay_factor"],
                )
                self.state.opt_state[0].hyperparams["learning_rate"] = self.lr_net
                self.opt_state_params[0].hyperparams["learning_rate"] = self.lr_params

                # Log learning rate decay
                n_decayed = decay.sum()
                if n_decayed > 0:
                    logger.info(
                        "Iter %d: Learning rate decayed for %d ensemble members",
                        it,
                        n_decayed,
                    )
                    logger.debug(
                        "  LR (net): %.2e - %.2e",
                        self.lr_net.min(),
                        self.lr_net.max(),
                    )
                    logger.debug(
                        "  LR (params): %.2e - %.2e",
                        self.lr_params.min(),
                        self.lr_params.max(),
                    )

                # Restore best weights on decay
                net_restored, self.params = v_restore_best(
                    decay,
                    self.state.params,
                    self.params,
                    self.net_best,
                    self.params_best,
                )
                self.state = self.state.replace(params=net_restored)

                # Check if training is finalized
                finalized = jnp.array(self.lr_net) < (
                    self.trainer_config["init_lr_net"]
                    * self.trainer_config["decay_factor"]
                    ** self.trainer_config["decay_steps"]
                )

                # Log parameter values periodically
                if it % 100 == 0:
                    logger.info(f"Iter {it} - Current parameter estimates:")
                    for i, param_name in enumerate(self.equation_config.parameters):
                        true_val = self.equation_config.parameter_values.get(
                            param_name, "unknown"
                        )
                        logger.info(
                            "  %s: %.4f ± %.4f (true: %s)",
                            param_name,
                            self.params[:, i].mean(),
                            self.params[:, i].std(),
                            true_val,
                        )

                # Display progress
                mse_best, _ = v_monitor_loss_test(
                    self.state_best.params, self.params_best, self.state_best, data_val
                )
                pbar.set_postfix(
                    {
                        "Train MSE": f"{mse_train.min():.2e}-{mse_train.max():.2e}",
                        "Val MSE": f"{mse_val.min():.2e}-{mse_val.max():.2e}",
                        "Best MSE": f"{mse_best.min():.2e}-{mse_best.max():.2e}",
                    }
                )

                if finalized.all():
                    logger.info(
                        "Training finalized at iteration %d "
                        "(all ensemble members converged)",
                        it,
                    )
                    break

        # Set to best params and mark as fitted
        self.state_best = self.state.replace(params=self.net_best)
        self.state = self.state.replace(params=self.net_best)
        self.params_best_ = self.params_best
        self.is_fitted_ = True

        # Log final results
        logger.info("Training completed!")
        logger.info("Final parameter estimates:")
        for i, param_name in enumerate(self.equation_config.parameters):
            true_val = self.equation_config.parameter_values.get(param_name, "unknown")
            param_mean = self.params_best[:, i].mean()
            param_std = self.params_best[:, i].std()
            bias = (
                param_mean - true_val if isinstance(true_val, (int, float)) else "N/A"
            )
            logger.info(
                "  %s: %.6f ± %.6f (true: %s, bias: %s)",
                param_name,
                param_mean,
                param_std,
                true_val,
                bias,
            )

        logger.info(
            "Best iterations - Min: %d, Max: %d, Mean: %.1f",
            self.it_best.min(),
            self.it_best.max(),
            self.it_best.mean(),
        )

        return self

    # Evaluates predictions at test points
    def posterior(self, X: np.ndarray) -> np.ndarray:
        """Get full posterior samples from ensemble."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before making predictions")

        assert self.state_best is not None
        assert self.params_best_ is not None
        assert self.mu_X is not None
        assert self.sigma_X is not None
        assert self.mu_y is not None
        assert self.sigma_y is not None

        # Normalize inputs
        x_rep = jnp.tile(X[jnp.newaxis, :, :], (self.ensemble_size, 1, 1))
        x_norm = vmap(lambda x, mu, std: (x - mu) / std, in_axes=(0, 0, 0))(
            x_rep, self.mu_X, self.sigma_X
        )

        # Get predictions
        samples = vmap(self.net_forward_test, in_axes=(0, 0, 0, 0))(
            self.state_best.params, self.params_best_, self.state_best, x_norm
        )

        # Denormalize outputs
        samples = vmap(lambda x, mu, std: x * std + mu, in_axes=(0, 0, 0))(
            samples, self.mu_y, self.sigma_y
        )

        return samples

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with uncertainty estimates."""
        samples = self.posterior(X)
        return samples.mean(0).reshape(-1), samples.std(0)

    def get_physical_component(
        self, X: np.ndarray, params: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Evaluate the physical component fp(x, θ)."""
        if params is None:
            if not self.is_fitted_:
                raise RuntimeError("Model must be fitted or params must be provided")
            assert self.params_best_ is not None
            params = self.params_best_.mean(0)

        # Create parameter namespace
        namespace = {
            param: params[i] for i, param in enumerate(self.equation_config.parameters)
        }

        # Evaluate physical equation
        fp_values = []
        for i in range(X.shape[0]):
            namespace["x"] = X[i]
            fp_values.append(
                eval(self.fp, {"__builtins__": {}}, namespace)
            )  # pylint: disable=eval-used

        return np.array(fp_values)

    def get_learned_component(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the learned component fa(x)."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before evaluation")

        assert self.state_best is not None
        assert self.state is not None
        assert self.mu_X is not None
        assert self.sigma_X is not None

        # Normalize inputs
        x_rep = jnp.tile(X[jnp.newaxis, :, :], (self.ensemble_size, 1, 1))
        x_norm = vmap(lambda x, mu, std: (x - mu) / std, in_axes=(0, 0, 0))(
            x_rep, self.mu_X, self.sigma_X
        )

        # Get learned component outputs
        fa_samples = vmap(
            lambda params, stats, x: self.state.apply_fn(
                {"params": params, "batch_stats": stats},
                x=x[:, self.fa_input],
                train=False,
            )
        )(self.state_best.params, self.state_best.batch_stats, x_norm)

        return fa_samples


class LearningRateSchedule:
    """Learning rate schedule with dynamic update capability.

    Attributes:
        lr: Current learning rate value
    """

    def __init__(self, initial_lr):
        """Initialize with initial learning rate."""
        self.lr = initial_lr

    def get_lr(self):
        """Get current learning rate."""
        return self.lr

    def set_lr(self, new_lr):
        """Set new learning rate."""
        self.lr = new_lr

    def __call__(self):
        """Return current learning rate when called."""
        return self.lr
