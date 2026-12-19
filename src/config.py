"""Configuration loading and environment metadata utilities."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys

import cvxpy as cp
import matplotlib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "experiment_settings.json"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
RAW_DIR = RESULTS_DIR / "raw"


def ensure_result_dirs():
    """Create report-aligned output directories if they do not exist."""
    for path in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR, RAW_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_settings(config_path=CONFIG_PATH):
    """Load centralized experiment settings from JSON."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_environment_metadata():
    """Collect runtime environment and package versions for reproducibility."""
    osqp_version = "unknown"
    try:
        import osqp

        osqp_version = getattr(osqp, "__version__", "unknown")
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "cvxpy": cp.__version__,
            "osqp": osqp_version,
        },
        "cvxpy_installed_solvers": list(cp.installed_solvers()),
    }
