"""Evaluation utilities for hybrid semi-parametric models.

This module provides functions for computing metrics and evaluating models
on different scenarios including out-of-distribution scenarios.
"""

import numpy as np
import pandas as pd

from ..utils.logging_config import get_logger

logger = get_logger(__name__)


def compute_metrics(model, X: np.ndarray, y: np.ndarray, scenario_name: str) -> dict:
    """Compute evaluation metrics for a given dataset.

    Args:
        model: Trained hybrid model
        X (np.ndarray): Input features
        y (np.ndarray): Target values
        scenario_name (str): Name of the evaluation scenario (e.g., 'train', 'test')

    Returns:
        dict: Dictionary containing computed metrics
    """
    # Ensure y is 1D
    y = np.squeeze(y)

    # Get ensemble-wise scores
    rmse_ensemble, r2_ensemble = model.v_score(X, y)

    # Get aggregate predictions
    y_pred_mean, y_pred_std = model.predict(X)
    y_pred_mean = np.squeeze(y_pred_mean)
    y_pred_std = np.squeeze(y_pred_std)

    # Compute aggregate metrics
    rmse_agg = np.sqrt(np.mean((y - y_pred_mean) ** 2))
    r2_agg = 1 - (np.sum((y - y_pred_mean) ** 2) / np.sum((y - np.mean(y)) ** 2))

    # Normalized metrics
    y_range = y.max() - y.min()
    y_mean = y.mean()
    nrmse_range = rmse_agg / y_range
    nrmse_mean = rmse_agg / y_mean

    metrics = {
        f"{scenario_name}_rmse_mean": float(rmse_ensemble.mean()),
        f"{scenario_name}_rmse_std": float(rmse_ensemble.std()),
        f"{scenario_name}_rmse_min": float(rmse_ensemble.min()),
        f"{scenario_name}_rmse_max": float(rmse_ensemble.max()),
        f"{scenario_name}_r2_mean": float(r2_ensemble.mean()),
        f"{scenario_name}_r2_std": float(r2_ensemble.std()),
        f"{scenario_name}_r2_min": float(r2_ensemble.min()),
        f"{scenario_name}_r2_max": float(r2_ensemble.max()),
        f"{scenario_name}_rmse_aggregate": float(rmse_agg),
        f"{scenario_name}_r2_aggregate": float(r2_agg),
        f"{scenario_name}_nrmse_range": float(nrmse_range),
        f"{scenario_name}_nrmse_mean": float(nrmse_mean),
    }

    logger.info(
        f"{scenario_name.upper()} - RMSE: {rmse_agg:.4f}, "
        f"R²: {r2_agg:.4f}, NRMSE: {nrmse_range:.4f}"
    )

    return metrics


def evaluate_ood_scenarios(model, data: pd.DataFrame, equation_config) -> dict:
    """Evaluate model on out-of-distribution scenarios.

    Args:
        model: Trained hybrid model
        data (pd.DataFrame): Full dataset containing OOD scenarios
        equation_config: Equation configuration (dict or HybridEquationConfig)

    Returns:
        dict: Dictionary with OOD metrics
    """
    # Handle both dict and HybridEquationConfig
    if isinstance(equation_config, dict):
        input_variables = equation_config["input_variables"]
    else:
        input_variables = equation_config.input_variables

    ood_metrics = {}

    # Define OOD scenarios
    ood_scenarios = {
        "test_x0": "test_x0",
        "test_x1": "test_x1",
        "test_x0x1": "test_x0x1",
    }

    for scenario_key, scenario_name in ood_scenarios.items():
        mask = data["scenario"] == scenario_name

        if mask.sum() == 0:
            logger.warning(f"No data found for scenario: {scenario_name}")
            continue

        x_ood = data.loc[mask, input_variables].values
        y_ood = data.loc[mask, "y_obs"].values

        metrics = compute_metrics(model, x_ood, y_ood, scenario_key)
        ood_metrics.update(metrics)

    return ood_metrics
