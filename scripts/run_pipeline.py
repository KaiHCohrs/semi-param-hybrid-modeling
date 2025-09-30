"""
Main pipeline script for hybrid semi-parametric models.

This script orchestrates the complete hybrid modeling pipeline including
data loading, model initialization, training, evaluation and result storage.
"""

import argparse

import numpy as np
import pandas as pd

from sphm.analysis.evaluations import compute_metrics, evaluate_ood_scenarios
from sphm.utils.logging_config import get_logger
from sphm.utils.pipeline import (
    get_module_and_class,
    load_data,
    save_model_state,
    save_parameter_results,
    save_predictions,
    setup_configuration,
    setup_logging,
    setup_run_directory,
)

# Set up basic logging using centralized configuration
logger = get_logger(__name__)


def apply_debug_mode(cfg):
    """Apply debug mode settings to configuration for quick testing.

    Args:
        cfg: Configuration object to modify
    """
    logger.warning("=" * 60)
    logger.warning("DEBUG MODE ENABLED - Using minimal settings for quick testing")
    logger.warning("=" * 60)

    debug_overrides = {
        "iterations": 10,
        "ensemble_size": 2,
        "batch_size": 16,
        "patience": 2,
        "decay_steps": 1,
    }

    # Apply debug overrides to model_config
    if "model_config" in cfg.hybrid_model_config:
        for key in ["ensemble_size"]:
            if key in debug_overrides:
                cfg.hybrid_model_config["model_config"][key] = debug_overrides[key]
                logger.warning("  model_config.%s = %s", key, debug_overrides[key])

    # Apply debug overrides to trainer_config
    if "trainer_config" in cfg.hybrid_model_config:
        for key in ["iterations", "batch_size", "patience", "decay_steps"]:
            if key in debug_overrides:
                cfg.hybrid_model_config["trainer_config"][key] = debug_overrides[key]
                logger.warning("  trainer_config.%s = %s", key, debug_overrides[key])

    # Apply debug overrides to mcmc_config
    if "mcmc_config" in cfg.hybrid_model_config:
        cfg.hybrid_model_config["mcmc_config"]["samples"] = 10
        cfg.hybrid_model_config["mcmc_config"]["burn_in"] = 10
        logger.warning("  mcmc_config.samples = 10")
        logger.warning("  mcmc_config.burn_in = 10")

    logger.warning("=" * 60)


def run_pipeline(
    args: argparse.Namespace,
):  # pylint: disable=too-many-locals,redefined-outer-name
    """Main pipeline function to orchestrate hybrid model training and evaluation.

    Configurations are loaded in setup_configuration and saved in
    setup_run_directory for reproducibility. The model is initialized
    dynamically based on the configuration.

    Args:
        args (argparse.Namespace): Command line arguments
    """
    # 1. Load and update the configuration (includes equation and hybrid model configs)
    cfg = setup_configuration(args)

    # Apply debug mode if requested
    if args.debug:
        apply_debug_mode(cfg)

    # 2. Setup run directory (saves configurations for reproducibility)
    run_dir = setup_run_directory(cfg, args)

    # 3. Setup logging
    setup_logging(run_dir)

    # 4. Set random seeds
    np.random.seed(args.seed)

    # 5. Load data
    data_path = cfg.paths["data_dir"] / args.data_file
    assert cfg.equation_config is not None, "equation_config must be set"
    x_train, y_train, x_test, y_test, data_full = load_data(
        data_path, cfg.equation_config
    )

    # 6. Initialize model dynamically using configuration
    logger.info("Initializing hybrid model...")
    assert cfg.module_name is not None, "module_name must be set"
    assert cfg.hybrid_model is not None, "hybrid_model must be set"
    model_class = get_module_and_class(cfg.module_name, cfg.hybrid_model)

    model = model_class(equation_config=cfg.equation_config, **cfg.hybrid_model_config)

    # Print model summary
    logger.info("%s", "\n" + model.summary())

    # Train model
    logger.info("Starting model training...")
    model.fit(x_train, y_train)
    logger.info("Training completed!")

    # Evaluate on training set
    logger.info("\nEvaluating on training set...")
    train_metrics = compute_metrics(model, x_train, y_train, "train")

    # Evaluate on test set
    logger.info("\nEvaluating on test set...")
    test_metrics = compute_metrics(model, x_test, y_test, "test")

    # Evaluate on OOD scenarios
    logger.info("\nEvaluating on OOD scenarios...")
    ood_metrics = evaluate_ood_scenarios(model, data_full, cfg.equation_config)

    # Combine all metrics
    all_metrics = {**train_metrics, **test_metrics, **ood_metrics}
    all_metrics["seed"] = args.seed
    all_metrics["equation_name"] = args.equation_name

    # Save metrics
    metrics_df = pd.DataFrame([all_metrics])
    metrics_df.to_csv(run_dir / "metrics" / "evaluation_metrics.csv", index=False)

    # Save parameter inference results
    logger.info("\nParameter Inference Results:")
    save_parameter_results(model, cfg.equation_config, run_dir)

    # Save predictions
    if args.save_predictions:
        logger.info("\nSaving predictions...")
        train_mask = data_full["scenario"] == "train"
        test_mask = data_full["scenario"] == "test"

        save_predictions(
            model, x_train, y_train, data_full[train_mask].index, run_dir, "train"
        )
        save_predictions(
            model, x_test, y_test, data_full[test_mask].index, run_dir, "test"
        )

    # Save model
    if args.save_model:
        logger.info("\nSaving model...")
        save_model_state(model, run_dir)

    logger.info("\nPipeline completed! Results saved to: %s", run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run hybrid semi-parametric model training pipeline"
    )

    parser.add_argument(
        "--equation_file",
        type=str,
        required=True,
        help="JSON file containing equation information",
    )
    parser.add_argument(
        "--equation_name",
        type=str,
        required=True,
        help="Name of the equation to use (e.g., 'equation_1_v1')",
    )
    parser.add_argument(
        "--data_file", type=str, required=True, help="CSV file containing the data"
    )
    parser.add_argument(
        "--hybrid_model_config",
        type=str,
        default="neural_network_base.yaml",
        help="YAML configuration file for the hybrid model",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Optional unique identifier for this run",
    )
    parser.add_argument(
        "--save_model", action="store_true", help="Save the trained model parameters"
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Save predictions and posterior samples",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Run in debug mode with minimal iterations and small "
            "ensemble for quick testing"
        ),
    )

    args = parser.parse_args()
    run_pipeline(args)
