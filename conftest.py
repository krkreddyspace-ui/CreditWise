"""
pytest configuration for CreditWise tests.
Adds the project root to sys.path and provisions a session-scoped temporary
models directory with synthetic trained artefacts so tests run cleanly in CI
without requiring Kaggle data or pre-trained model binaries.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TEMP_MODELS_DIR: Path | None = None
_TEMP_REPORTS_DIR: Path | None = None


def pytest_configure(config) -> None:
    """Point CREDITWISE_MODELS_DIR and CREDITWISE_REPORTS_DIR to fresh temp directories before collection."""
    global _TEMP_MODELS_DIR, _TEMP_REPORTS_DIR
    if "CREDITWISE_MODELS_DIR" not in os.environ:
        _TEMP_MODELS_DIR = Path(tempfile.mkdtemp(prefix="creditwise_test_models_"))
        os.environ["CREDITWISE_MODELS_DIR"] = str(_TEMP_MODELS_DIR)
    if "CREDITWISE_REPORTS_DIR" not in os.environ:
        _TEMP_REPORTS_DIR = Path(tempfile.mkdtemp(prefix="creditwise_test_reports_"))
        os.environ["CREDITWISE_REPORTS_DIR"] = str(_TEMP_REPORTS_DIR)


def pytest_unconfigure(config) -> None:
    """Clean up temporary model and report directories after the test session."""
    if _TEMP_MODELS_DIR is not None and _TEMP_MODELS_DIR.exists():
        shutil.rmtree(_TEMP_MODELS_DIR, ignore_errors=True)
    if _TEMP_REPORTS_DIR is not None and _TEMP_REPORTS_DIR.exists():
        shutil.rmtree(_TEMP_REPORTS_DIR, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def synthetic_model_artefacts():
    """Provision synthetic model artefacts in CREDITWISE_MODELS_DIR via src.bootstrap."""
    from src import api, predict
    from src.bootstrap import train_synthetic_fallback
    from src.config import BEST_MODEL_FILE, MODELS_DIR, PREPROCESSING_PIPELINE_FILE

    if not (BEST_MODEL_FILE.exists() and PREPROCESSING_PIPELINE_FILE.exists()):
        train_synthetic_fallback(MODELS_DIR)
        predict._artefact_cache.clear()
        api._artefacts_cache.clear()

    yield MODELS_DIR
