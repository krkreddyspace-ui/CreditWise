"""Deployment readiness tests covering Scenarios A, B, C, D, E and bundle packaging."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src.bootstrap import (
    download_model_bundle,
    ensure_model_artefacts,
    train_synthetic_fallback,
    verify_model_artefacts,
)
from src.config import get_api_url, is_production_env
from src.package_bundle import build_model_bundle


def test_scenario_a_actual_model_bundle_loads_and_verifies(tmp_path, monkeypatch):
    """Scenario A: non-synthetic trained bundle + reports ZIP downloads, verifies SHA-256, and passes."""
    src_models = tmp_path / "src_models"
    train_synthetic_fallback(src_models, n_rows=200)
    # Mark metadata as real trained model (not synthetic demo)
    meta_path = src_models / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["is_synthetic_demo"] = False
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    src_reports = tmp_path / "src_reports"
    (src_reports / "results").mkdir(parents=True)
    (src_reports / "results" / "model_comparison.csv").write_text(
        "Model,ROC-AUC\nXGBoost,0.86\n", encoding="utf-8"
    )

    monkeypatch.setattr("src.package_bundle.MODELS_DIR", src_models)
    monkeypatch.setattr("src.package_bundle.REPORTS_DIR", src_reports)

    (src_models / "reference_distribution.joblib").write_bytes(b"legacy")
    (src_reports / "results" / "applicants.csv").write_text("private")
    bundle_zip = tmp_path / "bundle.zip"
    _, sha256, included = build_model_bundle(bundle_zip)
    assert "models/best_model.joblib" in included
    assert "models/reference_distribution.json" in included
    assert "models/shap_background.joblib" not in included
    assert "models/reference_distribution.joblib" not in included
    assert "reports/results/applicants.csv" not in included
    assert "reports/results/model_comparison.csv" in included

    # Simulate clean container extracting via download_model_bundle
    dest_models = tmp_path / "dest_models"
    dest_reports = tmp_path / "dest_reports"
    monkeypatch.setattr(
        "src.bootstrap.urllib.request.urlretrieve",
        lambda url, dst: Path(dst).write_bytes(bundle_zip.read_bytes()),
    )

    download_model_bundle(
        "https://example.com/creditwise_model_bundle.zip",
        dest_models,
        reports_dir=dest_reports,
        expected_sha256=sha256,
    )
    loaded_meta = verify_model_artefacts(dest_models, fail_on_synthetic=True)
    assert loaded_meta["is_synthetic_demo"] is False
    assert (dest_reports / "results" / "model_comparison.csv").exists()

    with pytest.raises(ValueError, match="SHA256"):
        download_model_bundle("https://example.com/model.zip", tmp_path / "unsigned")
    with pytest.raises(ValueError, match="HTTPS"):
        download_model_bundle("http://example.com/model.zip", tmp_path / "plain", expected_sha256=sha256)

    # Checksum mismatch must abort
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_model_bundle(
            "https://example.com/creditwise_model_bundle.zip",
            tmp_path / "bad_dest",
            expected_sha256="0" * 64,
        )


def test_scenario_b_production_fails_loudly_when_models_missing(tmp_path, monkeypatch):
    """Scenario B: CREDITWISE_ENV=production aborts startup when models are missing or synthetic."""
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    monkeypatch.setattr("src.config.MODELS_DIR", empty_dir)
    monkeypatch.setattr("src.config.REPORTS_DIR", tmp_path / "empty_reports")
    monkeypatch.setenv("CREDITWISE_ENV", "production")
    monkeypatch.delenv("CREDITWISE_MODEL_URL", raising=False)
    monkeypatch.delenv("CREDITWISE_MODEL_SHA256", raising=False)

    assert is_production_env() is True
    with pytest.raises(RuntimeError, match="PRODUCTION STARTUP ABORTED"):
        ensure_model_artefacts()

    # Also fail loudly if only synthetic demo artefacts are present in production
    train_synthetic_fallback(empty_dir, n_rows=200)
    with pytest.raises(RuntimeError, match="PRODUCTION SAFETY FAILURE"):
        ensure_model_artefacts()


def test_scenario_c_dev_mode_uses_synthetic_fallback(tmp_path, monkeypatch):
    """Scenario C: CREDITWISE_ENV=development trains synthetic demo fallback when models are missing."""
    dev_dir = tmp_path / "dev_models"
    monkeypatch.setattr("src.config.MODELS_DIR", dev_dir)
    monkeypatch.setattr("src.config.REPORTS_DIR", tmp_path / "dev_reports")
    monkeypatch.setenv("CREDITWISE_ENV", "development")
    monkeypatch.delenv("CREDITWISE_MODEL_URL", raising=False)

    assert is_production_env() is False
    out_dir = ensure_model_artefacts()
    assert out_dir == dev_dir
    assert (dev_dir / "best_model.joblib").exists()


def test_scenario_d_and_e_api_url_and_zip_slip_safety(tmp_path, monkeypatch):
    """Scenario D/E: CREDITWISE_API_URL normalizes hostport without localhost fallback, and Zip Slip is blocked."""
    monkeypatch.delenv("CREDITWISE_API_URL", raising=False)
    assert get_api_url() is None

    monkeypatch.setenv("CREDITWISE_API_URL", "creditwise-api.onrender.com:10000")
    assert get_api_url() == "http://creditwise-api.onrender.com:10000"

    # Zip Slip attempt inside archive must be ignored safely
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.txt", "malicious")

    dest = tmp_path / "safe_models"
    monkeypatch.setattr(
        "src.bootstrap.urllib.request.urlretrieve",
        lambda url, dst: Path(dst).write_bytes(evil_zip.read_bytes()),
    )
    download_model_bundle(
        "https://example.com/evil.zip",
        dest,
        expected_sha256=hashlib.sha256(evil_zip.read_bytes()).hexdigest(),
    )
    assert not (tmp_path / "outside.txt").exists()


def test_bootstrap_cli_exits_nonzero_in_production_without_models(tmp_path):
    """Verify `python -m src.bootstrap` exits with code 1 in production when models are absent."""
    env = {
        **dict(__import__("os").environ),
        "CREDITWISE_ENV": "production",
        "CREDITWISE_MODELS_DIR": str(tmp_path / "missing"),
        "CREDITWISE_MODEL_URL": "",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "src.bootstrap"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "PRODUCTION STARTUP ABORTED" in proc.stderr or "PRODUCTION STARTUP ABORTED" in proc.stdout
