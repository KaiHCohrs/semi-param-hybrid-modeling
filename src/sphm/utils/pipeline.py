"""Pipeline utilities for semi-parametric hybrid modeling.

This module provides functions for setting up and running the complete
hybrid modeling pipeline, including configuration management, data loading,
and result saving.
"""

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

from .config import Config
from .logging_config import get_logger

logger = get_logger(__name__)


def get_module_and_class(module_path: str, class_name: str):
    """Dynamically imports a class from a module.

    Args:
        module_path (str): Path to the module.
        class_name (str): Name of the class to import.

    Returns:
        type: The imported class.
    """
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def override_seed_recursive(config: Dict, seed: int) -> None:
    """Recursively override all 'seed' keys in a nested configuration dictionary.

    Args:
        config (Dict): Configuration dictionary (modified in-place).
        seed (int): Seed value to set.
    """
    for key, value in config.items():
        if key == "seed":
            config[key] = seed
            logger.info(f"Overriding seed: {seed}")
        elif isinstance(value, dict):
            override_seed_recursive(value, seed)


def setup_configuration(args: argparse.Namespace) -> Config:
    """Set up configuration from file and command-line arguments.

    Loads both hybrid model configuration and equation configuration,
    applying any command-line overrides.

    Args:
        args (argparse.Namespace): Command-line arguments containing:
            - hybrid_model_config: Path to hybrid model config YAML
            - equation_file: Path to equation configurations JSON
            - equation_name: Name of specific equation to load

    Returns:
        Config: Configured Config object with loaded configurations.
    """
    # Load hybrid model configuration
    config_file = None
    if hasattr(args, "hybrid_model_config") and args.hybrid_model_config:
        config_file = args.hybrid_model_config

    cfg = Config(config_file=config_file)

    # Load equation configuration
    if hasattr(args, "equation_file") and hasattr(args, "equation_name"):
        equation_config_path = cfg.paths["data_dir"] / args.equation_file
        cfg.equation_config = load_equation_config(
            equation_config_path, args.equation_name
        )
        logger.info(f"Loaded equation: {args.equation_name}")

    # Override seed recursively if specified
    if hasattr(args, "seed") and args.seed is not None:
        override_seed_recursive(cfg.hybrid_model_config, args.seed)

    # Apply any other command-line argument overrides
    cfg.update_from_args(args)

    return cfg


def setup_run_directory(cfg: Config, args: argparse.Namespace) -> Path:
    """Set up run directory for storing results and save configurations.

    Creates directory structure and saves both equation and hybrid model
    configurations for reproducibility.

    Args:
        cfg (Config): Configuration object with loaded configurations.
        args (argparse.Namespace): Command-line arguments.

    Returns:
        Path: Path to the run directory.
    """
    # Generate run directory name
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_id = getattr(args, "run_id", None) or timestamp

    run_dir = cfg.paths["results_dir"] / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (run_dir / "models").mkdir(exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)
    (run_dir / "metrics").mkdir(exist_ok=True)

    # Save hybrid model configuration
    hybrid_config_path = run_dir / "hybrid_model_config.yaml"
    hybrid_config_dict = {
        "module_name": cfg.module_name,
        "hybrid_model": cfg.hybrid_model,
        "hybrid_model_config": cfg.hybrid_model_config,
    }
    with open(hybrid_config_path, "w", encoding="utf-8") as f:
        yaml.dump(hybrid_config_dict, f, default_flow_style=False)

    # Save equation configuration
    if hasattr(cfg, "equation_config"):
        equation_config_path = run_dir / "equation_config.json"
        with open(equation_config_path, "w", encoding="utf-8") as f:
            json.dump(cfg.equation_config, f, indent=2)

    # Save command-line arguments
    args_path = run_dir / "args.yaml"
    with open(args_path, "w", encoding="utf-8") as f:
        yaml.dump(vars(args), f, default_flow_style=False)

    logger.info(f"Created run directory: {run_dir}")
    logger.info(f"Saved configurations to {run_dir}")

    return run_dir


def setup_logging(run_dir: Path) -> None:
    """
    Set up logging for the run.

    Args:
        run_dir (Path): Run directory path.
    """
    from .logging_config import (  # pylint: disable=import-outside-toplevel
        setup_file_logging,
    )

    log_file = run_dir / "run.log"
    setup_file_logging(log_file)


def load_equation_config(config_path: Path, equation_name: str) -> dict:
    """Load equation configuration from JSON file.

    Args:
        config_path: Path to equation configurations JSON file
        equation_name: Name of the equation to load

    Returns:
        Dictionary containing equation configuration
    """
    with open(config_path, "r", encoding="utf-8") as f:
        equations = json.load(f)

    equation_config = next(
        (eq for eq in equations if eq["name"] == equation_name), None
    )

    if equation_config is None:
        raise ValueError(f"Equation '{equation_name}' not found in {config_path}")

    logger.info(f"Loaded equation configuration: {equation_name}")
    return equation_config


def load_hybrid_model_config(config_path: Path) -> tuple:
    """Load model and trainer configurations from YAML file.

    Args:
        config_path: Path to configuration YAML file

    Returns:
        Tuple of (module_name, hybrid_model, hybrid_model_config) dictionaries
    """
    with open(config_path, "r", encoding="utf-8") as f:
        configs = yaml.load(f, Loader=yaml.FullLoader)

    module_name = configs.get("module_name", {})
    hybrid_model = configs.get("hybrid_model", {})
    hybrid_model_config = configs.get("hybrid_model_config", {})

    logger.info(f"Loaded configurations from {config_path}")
    return module_name, hybrid_model, hybrid_model_config


def load_data(data_path: Path, equation_config: dict) -> tuple:
    """Load training and test data from CSV file.

    Args:
        data_path: Path to the data CSV file
        equation_config: Equation configuration dictionary

    Returns:
        Tuple of (X_train, y_train, X_test, y_test, data_full)
    """
    data = pd.read_csv(data_path)
    input_variables = equation_config["input_variables"]

    # Split by scenario
    train_mask = data["scenario"] == "train"
    test_mask = data["scenario"] == "test"

    x_train = data.loc[train_mask, input_variables].values
    y_train = data.loc[train_mask, "y_obs"].values

    x_test = data.loc[test_mask, input_variables].values
    y_test = data.loc[test_mask, "y_obs"].values

    logger.info(
        f"Loaded data: {x_train.shape[0]} training samples, "
        f"{x_test.shape[0]} test samples"
    )

    return x_train, y_train, x_test, y_test, data


def save_parameter_results(model, equation_config, run_dir: Path) -> pd.DataFrame:
    """Save inferred parameter values and statistics.

    Args:
        model: Trained hybrid model
        equation_config: Equation configuration (dict or HybridEquationConfig)
        run_dir (Path): Directory for saving results

    Returns:
        pd.DataFrame: DataFrame with parameter results
    """
    params_info = model.get_inferred_parameters()

    if params_info is None:
        logger.warning("No parameters were inferred")
        return None

    # Handle both dict and HybridEquationConfig
    if isinstance(equation_config, dict):
        parameter_values = equation_config.get("parameter_values", {})
    else:
        parameter_values = equation_config.parameter_values

    # Create DataFrame with ensemble parameter samples
    params_df = pd.DataFrame(params_info["samples"], columns=params_info["names"])

    # Add statistics
    summary_df = pd.DataFrame(
        {
            "parameter": params_info["names"],
            "mean": params_info["mean"],
            "std": params_info["std"],
            "true_value": [
                parameter_values.get(p, np.nan) for p in params_info["names"]
            ],
        }
    )

    # Compute additional statistics
    summary_df["bias"] = summary_df["mean"] - summary_df["true_value"]
    summary_df["mae"] = np.abs(
        params_info["samples"] - summary_df["true_value"].values
    ).mean(axis=0)
    summary_df["mse"] = (
        (params_info["samples"] - summary_df["true_value"].values) ** 2
    ).mean(axis=0)

    # Confidence intervals
    n_samples = params_info["samples"].shape[0]
    ci_half_width = 1.96 * (summary_df["std"] / np.sqrt(n_samples))
    summary_df["ci_lower"] = summary_df["mean"] - ci_half_width
    summary_df["ci_upper"] = summary_df["mean"] + ci_half_width

    # Save results
    params_df.to_csv(run_dir / "metrics" / "parameter_samples.csv", index=False)
    summary_df.to_csv(run_dir / "metrics" / "parameter_summary.csv", index=False)

    logger.info(f"Parameter inference results saved to {run_dir / 'metrics'}")
    logger.info("\nParameter Summary:")
    logger.info(summary_df.to_string(index=False))

    return summary_df


def save_predictions(  # pylint: disable=too-many-positional-arguments,invalid-name
    model,
    X: np.ndarray,
    y: np.ndarray,
    data_indices: pd.Index,
    run_dir: Path,
    scenario_name: str,
):
    """Save model predictions with uncertainty.

    Args:
        model: Trained hybrid model
        X (np.ndarray): Input features
        y (np.ndarray): True target values
        data_indices (pd.Index): DataFrame indices for alignment
        run_dir (Path): Directory for saving results
        scenario_name (str): Name of the scenario
    """
    y_pred_mean, y_pred_std = model.predict(X)

    # Ensure all arrays are 1D for DataFrame
    y = np.squeeze(y)
    y_pred_mean = np.squeeze(y_pred_mean)
    y_pred_std = np.squeeze(y_pred_std)

    predictions_df = pd.DataFrame(
        {
            "y_true": y,
            "y_pred_mean": y_pred_mean,
            "y_pred_std": y_pred_std,
            "residual": y - y_pred_mean,
            "scenario": scenario_name,
        },
        index=data_indices,
    )

    # Get full posterior samples if needed
    posterior_samples = model.posterior(X)

    # Save predictions
    output_path = run_dir / "predictions" / f"{scenario_name}_predictions.csv"
    predictions_df.to_csv(output_path)

    # Save posterior samples (optional, can be large)
    posterior_path = run_dir / "predictions" / f"{scenario_name}_posterior.npy"
    np.save(posterior_path, posterior_samples)

    logger.info(f"Predictions saved to {output_path}")


def save_model_state(model, run_dir: Path):
    """Save trained model state.

    Args:
        model: Trained hybrid model
        run_dir (Path): Directory for saving model
    """

    # For JAX models, we typically save params separately
    params_path = run_dir / "models" / "model_params.npz"

    np.savez(
        params_path,
        net_params=model.net_best,
        params_best=model.params_best_,
        mu_X=model.mu_X,
        sigma_X=model.sigma_X,
        mu_y=model.mu_y,
        sigma_y=model.sigma_y,
    )

    logger.info(f"Model parameters saved to {params_path}")
