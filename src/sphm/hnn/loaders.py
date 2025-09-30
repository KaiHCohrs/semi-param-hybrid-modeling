"""Tools for loading a synthetic or real dataset."""

from functools import partial

from jax import jit
from jax import numpy as jnp
from jax import random, vmap
from torch.utils import data


class BootstrapLoader(data.Dataset):
    """Bootstrap data loader for ensemble training.

    Creates bootstrapped partitions of data for ensemble training with
    separate normalization constants for each ensemble member.

    Attributes:
        N: Number of samples in dataset
        batch_size: Size of batches to generate
        ensemble_size: Number of ensemble members
        split: Train/validation split ratio
        key: Random key for sampling
        normalize: Whether to normalize data
        data_train: Training data for each ensemble member
        data_val: Validation data for each ensemble member
        norm_const: Normalization constants for each ensemble member
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        X,  # pylint: disable=invalid-name
        y,
        batch_size=128,
        ensemble_size=32,
        split=0.8,
        rng_key=random.PRNGKey(1234),
        normalize=False,
    ):
        # Initialization
        self.N = X.shape[0]  # pylint: disable=invalid-name
        self.batch_size = min(batch_size, X.shape[0])
        self.ensemble_size = ensemble_size
        self.split = split
        self.key = rng_key
        self.normalize = normalize

        # Create the bootstrapped partitions
        keys = random.split(rng_key, ensemble_size)
        if split < 1:
            self.data_train, self.data_val = vmap(self.__bootstrap, (None, None, 0))(
                X, y, keys
            )
            (self.x_train, self.y_train) = self.data_train
        else:
            self.data_train, self.data_val = vmap(
                self.__bootstrap_train_only, (None, None, 0)
            )(X, y, keys)
            (self.x_train, self.y_train) = self.data_train

        # Each bootstrapped data-set has its own normalization constants
        self.norm_const = vmap(self.normalization_constants, in_axes=(0, 0))(
            self.x_train, self.y_train
        )

        # For analysis reasons
        self.norm_const_val = vmap(self.normalization_constants, in_axes=(0, 0))(
            *self.data_val
        )

    def normalization_constants(self, X, y):  # pylint: disable=invalid-name
        """Compute normalization constants for data.

        Args:
            X: Input features
            y: Target values

        Returns:
            Tuple of ((mu_X, sigma_X), (mu_y, sigma_y)) normalization constants
        """
        if self.normalize:
            mu_X, sigma_X = X.mean(0), X.std(0)  # pylint: disable=invalid-name
            mu_y, sigma_y = jnp.zeros(
                y.shape[1],
            ), jnp.abs(
                y
            ).max(0) * jnp.ones(
                y.shape[1],
            )
        else:
            mu_X, sigma_X = 0, 1  # pylint: disable=invalid-name
            mu_y, sigma_y = 0, 1

        return (mu_X, sigma_X), (mu_y, sigma_y)

    def __bootstrap(self, X, y, key):  # pylint: disable=invalid-name
        # TODO Proper Bootstrap is happening outside. In here we take the
        # whole dataset and split it
        idx = random.choice(key, self.N, (self.N,), replace=False)
        idx_train = idx[: jnp.floor(self.N * self.split).astype(int)]
        idx_test = idx[jnp.floor(self.N * self.split).astype(int) :]

        inputs_train = X[idx_train, :]
        targets_train = y[idx_train, :]

        inputs_test = X[idx_test, :]
        targets_test = y[idx_test, :]

        return (inputs_train, targets_train), (inputs_test, targets_test)

    def __bootstrap_train_only(self, X, y, key):  # pylint: disable=invalid-name
        idx = random.choice(key, self.N, (self.N,), replace=False).sort()

        inputs_train = X[idx]
        targets_train = y[idx]

        inputs_test = X[idx]
        targets_test = y[idx]

        return (inputs_train, targets_train), (inputs_test, targets_test)

    @partial(jit, static_argnums=(0,))
    def __data_generation(self, key, X, y, norm_const):  # pylint: disable=invalid-name
        """Generate data batch with normalization."""
        (mu_X, sigma_X), (mu_y, sigma_y) = norm_const  # pylint: disable=invalid-name
        idx = random.choice(key, self.N, (self.batch_size,), replace=False)
        X = X[idx, :]
        y = y[idx, :]
        X = (X - mu_X) / sigma_X
        y = (y - mu_y) / sigma_y
        return X, y

    def __getitem__(self, index):
        """Generate one batch of data."""
        self.key, _subkey = random.split(self.key)
        keys = random.split(self.key, self.ensemble_size)
        inputs, targets = vmap(self.__data_generation, (0, 0, 0, 0))(
            keys, self.x_train, self.y_train, self.norm_const
        )
        return inputs, targets
