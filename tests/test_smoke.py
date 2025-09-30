import importlib
import os
import subprocess
import sys

import pytest


@pytest.mark.smoke
def test_import_package():
    """Smoke-test that the package imports."""
    try:
        pkg = importlib.import_module("sphm")
    except Exception:
        raise Exception("Failed to import package")

    assert pkg is not None


@pytest.mark.smoke
def test_pipeline_runs_in_debug_mode():
    """Run the pipeline in debug mode with minimal iterations.

    Verifies basic functionality. Uses the same configuration as the
    VS Code launch.json debug configuration.
    """
    # Run the pipeline in debug mode
    pipeline_script = os.path.join("scripts", "run_pipeline.py")
    cmd = [
        sys.executable,
        pipeline_script,
        "--equation_file",
        "hybrid_equations/example_eq.json",
        "--equation_name",
        "test_example",
        "--data_file",
        "test_data.csv",
        "--hybrid_model_config",
        "neural_network_base.yaml",
        "--seed",
        "42",
        "--run_id",
        "smoke_test",
        "--debug",
    ]

    res = subprocess.run(cmd, check=False, capture_output=True, text=True)

    assert res.returncode == 0, (
        f"Pipeline failed with exit code {res.returncode}\n"
        f"STDOUT:\n{res.stdout}\n"
        f"STDERR:\n{res.stderr}"
    )
