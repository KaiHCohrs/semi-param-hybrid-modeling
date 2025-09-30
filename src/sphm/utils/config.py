"""Configuration management module for semi-parametric hybrid modeling.

This module provides a configuration class for managing model, dataset and trainer
configurations from YAML files and command-line arguments. It supports flexible
configuration structures for different hybrid model types (e.g., neural network-based,
Bayesian methods) by dynamically loading model classes from specified modules.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .logging_config import get_logger


def get_project_root() -> Path:
    """
    Get the project root directory.

    This function finds the project root by looking for the setup.py file
    or pyproject.toml file, making it work regardless of where the script
    is run from within the repository.

    Returns:
        Path: Path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be found.
    """
    current_path = Path(__file__).resolve()

    for parent in [current_path] + list(current_path.parents):
        if (parent / "setup.py").exists() or (parent / "pyproject.toml").exists():
            return parent

    raise FileNotFoundError(
        "Could not find project root directory. "
        "Make sure you're running from within the project directory."
    )


class Config:
    """Configuration management class for semi-parametric hybrid modeling.

    This class handles loading configuration from YAML files, setting up project paths
    and updating configurations with command-line arguments. It supports adaptive
    configuration loading for different hybrid model types, storing the module path,
    model class name, and model-specific configurations.

    Expected YAML structure:
        module_name: path.to.module
        hybrid_model: ModelClassName
        hybrid_model_config: {...}
    """

    def __init__(
        self, config_file: Optional[str] = None, root_dir: Optional[str] = None
    ):
        """
        Initialize the configuration manager.

        Args:
            config_file (str, optional): Path to the YAML configuration file.
                If None, uses default from project root.
            root_dir (str, optional): Root directory of the project.
                If None, auto-detects project root.
        """
        if root_dir is None:
            self.root_dir = get_project_root()
        else:
            self.root_dir = Path(root_dir).resolve()

        if config_file is None:
            self.config_file = self.root_dir / "configs" / "neural_network_base.yaml"
        else:
            self.config_file = self.root_dir / "configs" / Path(config_file)

        # Initialize attributes that will be set by _load_config
        self.module_name: Optional[str] = None
        self.hybrid_model: Optional[str] = None
        self.hybrid_model_config: Dict[str, Any] = {}

        self._load_config()
        self.paths = self._setup_paths()

        # Will be set by setup_configuration
        self.equation_config: Optional[Dict[str, Any]] = None

    def _load_config(self):
        """Loads configuration from a YAML file.

        Supports flexible configuration structure for different hybrid models:
        - module_name: Module path where the hybrid model class is defined
        - hybrid_model: Name of the hybrid model class
        - hybrid_model_config: Dictionary containing model-specific configuration
        """
        try:
            with open(self.config_file, "r", encoding="utf-8") as file:
                config_data = yaml.safe_load(file)

                # Store module and model class information
                self.module_name = config_data.get("module_name", None)
                self.hybrid_model = config_data.get("hybrid_model", None)

                # Store the hybrid model configuration (flexible structure)
                self.hybrid_model_config = config_data.get("hybrid_model_config", {})

        except FileNotFoundError:
            logger = get_logger(__name__)
            logger.error(f"Config file not found at: {self.config_file}")
            raise

    def _setup_paths(self) -> Dict[str, Path]:
        """Manages project-specific paths."""
        return {
            "src_dir": self.root_dir / "src",
            "data_dir": self.root_dir / "data",
            "results_dir": self.root_dir / "results",
            "config_dir": self.root_dir / "configs",
            "scripts_dir": self.root_dir / "scripts",
            "logs_dir": self.root_dir / "logs",
            "challenges_dir": self.root_dir / "challenges",
        }

    def update_from_args(self, args: argparse.Namespace):
        """Updates config with command-line arguments.

        Args:
            args (argparse.Namespace): Command-line arguments namespace.
        """
        logger = get_logger(__name__)

        # Update nested configuration structure
        for group in ["model_config", "trainer_config", "mcmc_config"]:
            if group in self.hybrid_model_config:
                group_config = self.hybrid_model_config[group]
                if isinstance(group_config, dict):
                    for key in group_config.keys():
                        if hasattr(args, key) and getattr(args, key) is not None:
                            self.hybrid_model_config[group][key] = getattr(args, key)
                            logger.info(
                                "Overriding %s -> %s with value: %s",
                                group,
                                key,
                                getattr(args, key),
                            )

    def __repr__(self):
        """Provides a string representation for logging."""
        lines = [
            f"Module: {self.module_name}",
            f"Hybrid Model: {self.hybrid_model}",
            f"Hybrid Model Config: {self.hybrid_model_config}",
        ]
        return "\n".join(lines)
