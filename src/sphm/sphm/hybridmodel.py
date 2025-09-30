"""Base classes for semi-parametric hybrid models.

This module provides the foundation for hybrid models that combine physical
knowledge (parametric components) with learned components (non-parametric).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class HybridEquationConfig:
    """
    Configuration class for hybrid equations that defines the structure
    of semi-parametric models combining physical knowledge (fp) and
    learned components (fa).
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize hybrid equation configuration.

        Args:
            config (dict): Configuration dictionary containing:
                - input_variables: list of str, input variable names
                    (e.g., ['x0', 'x1'])
                - fa_input: list of int, indices of input_variables used
                    for learned component
                - fp: str, mathematical expression for physical component
                - parameters: list of str, parameter names to infer
                - type: str, combination type (e.g., 'fp + fa', 'fp * fa', 'fp / fa')
                - name: str, identifier for the equation (optional)
                - prior_distribution: str or dict, prior distribution type(s).
                    Can be a single string (e.g., 'normal', 'uniform',
                    'lognormal', 'gamma', 'beta', 'truncated_normal')
                    or a dict mapping parameter names to distributions.
                - prior_parameters: dict, prior distribution parameters.
                    Can specify global parameters or parameter-specific ones.
                    Examples:
                    - {'mean': 0, 'std': 1} for global normal prior
                    - {'a': {'mean': 0, 'std': 1}, 'b': {'low': -5, 'high': 5}}
                       for parameter-specific
                - parameter_values: dict, ground truth values
                    (may be partially unknown)
                - equation_gt: str (optional), ground truth equation if known
                - initial_guess: dict (optional), initial guesses for
                    parameters (backward compatibility)
                - uncertainty: dict (optional), uncertainty around initial
                    guess (backward compatibility)
                - constraint: str (optional), constraints on outputs
                    (e.g., 'positive')

        Examples:
            >>> # Global normal prior
            >>> config = {
            ...     'parameters': ['a', 'b'],
            ...     'prior_distribution': 'normal',
            ...     'prior_parameters': {'mean': 0, 'std': 1},
            ...     ...
            ... }

            >>> # Parameter-specific priors
            >>> config = {
            ...     'parameters': ['a', 'b'],
            ...     'prior_distribution': {
            ...         'a': 'normal', 'b': 'uniform'
            ...     },
            ...     'prior_parameters': {
            ...         'a': {'mean': 0, 'std': 1},
            ...         'b': {'low': -5, 'high': 5}
            ...     },
            ...     ...
            ... }
        """
        self.input_variables = config["input_variables"]
        self.fa_input = config["fa_input"]
        self.fp = config["fp"]
        self.parameters = config["parameters"]
        self.type = config["type"]
        self.name = config.get("name", None)
        self.parameter_values = config.get("parameter_values", {})
        self.equation_gt = config.get("equation_gt", None)

        # Additional optional fields
        self.initial_guess = config.get("initial_guess", {})
        self.prior_distribution = config.get("prior_distribution", {})
        self.prior_parameters = config.get("prior_parameters", {})
        self.constraint = config.get("constraint", None)
        self.uncertainty = config.get("uncertainty", {})

    @property
    def n_inputs(self) -> int:
        """Total number of input variables."""
        return len(self.input_variables)

    @property
    def n_fa_inputs(self) -> int:
        """Number of inputs to the learned component."""
        return len(self.fa_input)

    @property
    def n_parameters(self) -> int:
        """Number of parameters to infer."""
        return len(self.parameters)

    def get_known_parameters(self) -> Dict[str, float]:
        """Return parameters that are known (not being inferred).

        Returns:
            Dict[str, float]: Dictionary of known parameter names and values.
        """
        return {
            k: v for k, v in self.parameter_values.items() if k not in self.parameters
        }

    def get_unknown_parameters(self) -> List[str]:
        """Return parameter names that need to be inferred.

        Returns:
            List[str]: List of parameter names to be inferred.
        """
        return self.parameters

    def validate(self) -> bool:
        """Validate configuration consistency.

        Returns:
            bool: True if configuration is valid.

        Raises:
            ValueError: If configuration is invalid.
        """
        # Check fa_input indices are valid
        if max(self.fa_input) >= self.n_inputs:
            raise ValueError("fa_input indices exceed number of input variables")

        # Check parameters to infer are subset of parameter_values
        for param in self.parameters:
            if param not in self.parameter_values:
                raise ValueError(f"Parameter {param} to infer not in parameter_values")

        # Check type is valid (ignore spaces)
        valid_types = [
            "fp + fa",
            "fa + fp",
            "fp * fa",
            "fa * fp",
            "fp / fa",
            "fa / fp",
            "a0 / (fp + fa)",
        ]

        # Normalize by removing spaces for comparison
        normalized_type = self.type.replace(" ", "")
        normalized_valid_types = [vt.replace(" ", "") for vt in valid_types]
        if normalized_type not in normalized_valid_types:
            raise ValueError(f"Invalid equation type: {self.type}")

        return True


class BaseSemiParamHybridModel(ABC, BaseEstimator, RegressorMixin):
    """Abstract base class for semi-parametric hybrid models.

    This class combines physical knowledge (parametric component) with
    learned components (non-parametric component). It provides a unified
    interface for different hybrid modeling approaches including neural
    network-based (EnsembleHybridJNN) and symbolic regression-based
    (EnsembleHybridBMS) methods.
    """

    def __init__(
        self,
        equation_config: Union[Dict[str, Any], HybridEquationConfig],
        model_config: Optional[Dict[str, Any]] = None,
        trainer_config: Optional[Dict[str, Any]] = None,
        seed: int = 1,
        **kwargs,  # pylint: disable=unused-argument
    ):
        """Initialize the hybrid model.

        Args:
            equation_config (Union[dict, HybridEquationConfig]):
                Configuration defining the hybrid equation structure.
            model_config (dict, optional): Model-specific configuration
                (e.g., network architecture).
            trainer_config (dict, optional): Training configuration
                (e.g., learning rates, iterations).
            seed (int): Random seed for reproducibility. Defaults to 1.
            **kwargs: Additional keyword arguments (ignored for compatibility).
        """
        if isinstance(equation_config, dict):
            self.equation_config = HybridEquationConfig(equation_config)
        else:
            self.equation_config = equation_config

        self.equation_config.validate()

        self.model_config = model_config or {}
        self.trainer_config = trainer_config or {}
        self.seed = seed

        # State variables to be set during training
        self.is_fitted_ = False
        self.params_best_: Optional[np.ndarray] = None
        self.train_history_: Dict[str, Any] = {}

    @abstractmethod
    def fit(  # pylint: disable=invalid-name
        self, X: np.ndarray, y: np.ndarray
    ) -> "BaseSemiParamHybridModel":
        """Fit the hybrid model to training data.

        Args:
            X (np.ndarray): Training input data of shape
                (n_samples, n_features).
            y (np.ndarray): Training target values of shape
                (n_samples,) or (n_samples, 1).

        Returns:
            BaseSemiParamHybridModel: Fitted model instance.
        """

    @abstractmethod
    def predict(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:  # pylint: disable=invalid-name
        """Make predictions with uncertainty estimates.

        Args:
            X (np.ndarray): Input data for prediction of shape
            (n_samples, n_features).

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing:
                - y_pred (np.ndarray): Predicted mean values
                  of shape (n_samples,).
                - y_std (np.ndarray): Predicted standard deviations
                  (uncertainty) of shape (n_samples,).
        """

    @abstractmethod
    def posterior(self, X: np.ndarray) -> np.ndarray:  # pylint: disable=invalid-name
        """Get full posterior samples from ensemble.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).

        Returns:
            np.ndarray: Posterior samples from ensemble members of
                shape (n_ensemble, n_samples).
        """

    @abstractmethod
    def get_physical_component(  # pylint: disable=invalid-name
        self, X: np.ndarray, params: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Evaluate the physical component fp(x, θ) of the model.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
            params (np.ndarray, optional): Parameter values. If None, use
                fitted values.

        Returns:
            np.ndarray: Physical component predictions of shape (n_samples,).
        """

    @abstractmethod
    def get_learned_component(
        self, X: np.ndarray
    ) -> np.ndarray:  # pylint: disable=invalid-name
        """Evaluate the learned component fa(x) of the model.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
                Only features specified in fa_input will be used.

        Returns:
            np.ndarray: Learned component predictions of shape (n_samples,)
            or (n_ensemble, n_samples).
        """

    def sample_initial_parameters(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements  # noqa: E501
        self, ensemble_size: int, seed: Optional[int] = None
    ) -> np.ndarray:
        """Sample initial parameter values from prior distributions.

        Samples initial values for the ensemble based on the prior
        distributions specified in the equation configuration. Supports
        multiple distribution types.

        Args:
            ensemble_size (int): Number of ensemble members to initialize.
            seed (int, optional): Random seed for reproducibility.

        Returns:
            np.ndarray: Initial parameter samples of shape
                (ensemble_size, n_parameters).

        Raises:
            ValueError: If prior distribution type is not supported.
        """
        if seed is not None:
            np.random.seed(seed)

        n_params = self.equation_config.n_parameters
        initial_params = np.zeros((ensemble_size, n_params))

        # Get prior configuration
        prior_dist = self.equation_config.prior_distribution
        prior_params = self.equation_config.prior_parameters

        # If no prior specified, use initial_guess with uncertainty or uniform
        if not prior_dist or not prior_params:
            if (
                hasattr(self.equation_config, "initial_guess")
                and self.equation_config.initial_guess
            ):
                # Sample around initial guess with specified uncertainty
                initial = np.array(
                    [
                        self.equation_config.initial_guess.get(p, 0.0)
                        for p in self.equation_config.parameters
                    ]
                )

                if (
                    hasattr(self.equation_config, "uncertainty")
                    and self.equation_config.uncertainty
                ):
                    uncertainty = np.array(
                        [
                            self.equation_config.uncertainty.get(p, 1.0)
                            for p in self.equation_config.parameters
                        ]
                    )
                else:
                    uncertainty = np.ones(n_params)

                initial_params = np.random.normal(
                    size=(ensemble_size, n_params)
                ) * uncertainty.reshape(1, -1) + initial.reshape(1, -1)
            else:
                # Default: uniform distribution [-10, 10]
                initial_params = np.random.uniform(
                    -10, 10, size=(ensemble_size, n_params)
                )

            return initial_params

        # Sample from specified prior for each parameter
        for i, param_name in enumerate(self.equation_config.parameters):
            # Get distribution for this parameter
            # (could be parameter-specific or global)
            if isinstance(prior_dist, dict):
                dist_type = prior_dist.get(param_name, "normal")
            else:
                dist_type = prior_dist

            # Get parameters for this distribution
            if isinstance(prior_params, dict):
                if param_name in prior_params:
                    dist_params = prior_params[param_name]
                else:
                    # Try to get global parameters
                    dist_params = prior_params
            else:
                dist_params = prior_params

            # Sample based on distribution type
            if dist_type == "normal":
                mean = dist_params.get("mean", 0.0)
                std = dist_params.get("std", 1.0)
                initial_params[:, i] = np.random.normal(mean, std, size=ensemble_size)

            elif dist_type == "uniform":
                low = dist_params.get("low", -10.0)
                high = dist_params.get("high", 10.0)
                initial_params[:, i] = np.random.uniform(low, high, size=ensemble_size)

            elif dist_type == "lognormal":
                mean = dist_params.get("mean", 0.0)
                std = dist_params.get("std", 1.0)
                initial_params[:, i] = np.random.lognormal(
                    mean, std, size=ensemble_size
                )

            elif dist_type == "truncated_normal":
                mean = dist_params.get("mean", 0.0)
                std = dist_params.get("std", 1.0)
                low = dist_params.get("low", -np.inf)
                high = dist_params.get("high", np.inf)

                # Sample and truncate
                samples = np.random.normal(mean, std, size=ensemble_size)
                samples = np.clip(samples, low, high)
                initial_params[:, i] = samples

            elif dist_type == "gamma":
                shape = dist_params.get("shape", 2.0)
                scale = dist_params.get("scale", 1.0)
                initial_params[:, i] = np.random.gamma(shape, scale, size=ensemble_size)

            elif dist_type == "beta":
                alpha = dist_params.get("alpha", 2.0)
                beta = dist_params.get("beta", 2.0)
                initial_params[:, i] = np.random.beta(alpha, beta, size=ensemble_size)

            else:
                raise ValueError(f"Unsupported prior distribution: {dist_type}")

        return initial_params

    def get_inferred_parameters(self) -> Dict[str, Any]:
        """Get the inferred parameter values with statistics.

        Returns:
            dict: Dictionary containing:
                - 'mean': mean parameter values across ensemble
                - 'std': standard deviation across ensemble
                - 'samples': all ensemble parameter samples
                - 'names': parameter names

        Raises:
            RuntimeError: If model has not been fitted yet.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before accessing parameters")

        if self.params_best_ is None:
            raise RuntimeError("No parameters available")

        return {
            "mean": np.mean(self.params_best_, axis=0),
            "std": np.std(self.params_best_, axis=0),
            "samples": self.params_best_,
            "names": self.equation_config.parameters,
        }

    def v_score(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:  # pylint: disable=invalid-name
        """Compute ensemble-wise scores (RMSE and R²).

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
            y (np.ndarray): True target values of shape (n_samples,).

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing:
                - rmse (np.ndarray): RMSE for each ensemble member
                of shape (n_ensemble,).
                - r2 (np.ndarray): R² score for each ensemble member
                of shape (n_ensemble,).
        """
        y_pred = self.posterior(X)

        # Squeeze out singleton dimensions and ensure y is properly shaped
        y_pred = np.squeeze(y_pred)  # Remove any singleton dimensions
        y = np.squeeze(y)

        # Handle different prediction shapes
        if y_pred.ndim == 2:
            # Shape: (n_ensemble, n_samples)
            y_broadcast = np.broadcast_to(y, y_pred.shape)
        else:
            raise ValueError(f"Unexpected prediction shape: {y_pred.shape}")

        # RMSE per ensemble member
        squared_diff = (y_pred - y_broadcast) ** 2
        mse = np.mean(squared_diff, axis=1)
        rmse = np.sqrt(mse)

        # R² per ensemble member
        y_mean = np.mean(y_broadcast, axis=1)
        total_ss = np.sum((y_broadcast - y_mean[:, None]) ** 2, axis=1)
        residual_ss = np.sum((y_pred - y_broadcast) ** 2, axis=1)
        r2 = 1 - (residual_ss / total_ss)

        return rmse, r2

    def score(
        self, X: np.ndarray, y: np.ndarray, sample_weight=None
    ) -> Tuple[
        float, float
    ]:  # pylint: disable=invalid-name,arguments-differ,unused-argument
        """Compute aggregate scores using ensemble mean predictions.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
            y (np.ndarray): True target values of shape (n_samples,).
            sample_weight: Ignored, for sklearn compatibility.

        Returns:
            Tuple[float, float]: A tuple containing:
                - rmse (float): Root mean squared error.
                - r2 (float): R² score.
        """
        y_pred, _ = self.predict(X)

        mse = np.mean((y - y_pred) ** 2)
        rmse = np.sqrt(mse)

        ss_tot = np.sum((y - np.mean(y)) ** 2)
        ss_res = np.sum((y - y_pred) ** 2)
        r2 = 1 - (ss_res / ss_tot)

        return rmse, r2

    def get_equation_string(self) -> str:
        """Get a string representation of the hybrid equation.

        Returns:
            str: String representation of the hybrid equation.
        """
        fp = self.equation_config.fp
        equation_type = self.equation_config.type
        fa_inputs = [
            self.equation_config.input_variables[i]
            for i in self.equation_config.fa_input
        ]

        fa_str = f"fa({', '.join(fa_inputs)})"

        return equation_type.replace("fp", fp).replace("fa", fa_str)

    def __repr__(self) -> str:
        """String representation of the model."""
        status = "fitted" if self.is_fitted_ else "not fitted"
        return (
            f"{self.__class__.__name__}("
            f"equation={self.equation_config.name}, "
            f"status={status})"
        )

    def summary(self) -> str:
        """Generate a summary of the model configuration and results.

        Returns:
            str: Formatted summary string.
        """
        lines = [
            "=" * 60,
            f"Hybrid Model: {self.__class__.__name__}",
            "=" * 60,
            f"Equation Name: {self.equation_config.name}",
            f"Equation Type: {self.equation_config.type}",
            f"Equation: {self.get_equation_string()}",
            "",
            f"Input Variables: {self.equation_config.input_variables}",
            f"FA Inputs: {[self.equation_config.input_variables[i] for i in self.equation_config.fa_input]}",  # noqa: E501
            f"Parameters to Infer: {self.equation_config.parameters}",
            "",
        ]

        if self.is_fitted_:
            lines.append("Model Status: FITTED")
            params = self.get_inferred_parameters()
            if params is not None:
                lines.append("")
                lines.append("Inferred Parameters:")
                for name, mean, std in zip(
                    params["names"], params["mean"], params["std"]
                ):
                    true_val = self.equation_config.parameter_values.get(
                        name, "unknown"
                    )
                    lines.append(f"  {name}: {mean:.6f} ± {std:.6f} (true: {true_val})")
        else:
            lines.append("Model Status: NOT FITTED")

        lines.append("=" * 60)
        return "\n".join(lines)
