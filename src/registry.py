"""
CreditWise — Lightweight Model Registry & Versioning
====================================================
Stores versioned model artefacts under `models/registry/<version>/` and
maintains a `models/registry/champion.json` pointer for serving and promotion.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from src import config as cfg


def get_registry_dir() -> Path:
    """Return the active registry directory under MODELS_DIR."""
    return Path(cfg.MODELS_DIR) / "registry"


def get_champion_pointer_file() -> Path:
    return get_registry_dir() / "champion.json"


def compute_dataset_hash(df_or_path: Any) -> str:
    """Compute a short deterministic SHA-256 fingerprint of a dataset file or DataFrame."""
    h = hashlib.sha256()
    if isinstance(df_or_path, (str, Path)) and Path(df_or_path).exists():
        with open(df_or_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    else:
        payload = json.dumps(
            {
                "shape": list(getattr(df_or_path, "shape", [])),
                "columns": [str(c) for c in getattr(df_or_path, "columns", [])],
            },
            sort_keys=True,
        ).encode("utf-8")
        h.update(payload)
        if hasattr(df_or_path, "columns"):
            from pandas.util import hash_pandas_object

            h.update(hash_pandas_object(df_or_path, index=False).to_numpy().tobytes())
    return h.hexdigest()[:12]


def register_model_version(
    version: str,
    model: Any,
    calibrated_model: Any,
    pipeline: Any,
    feature_names: list[str],
    metadata: dict[str, Any],
    metrics: list[dict[str, Any]],
    make_champion: bool = True,
) -> Path:
    """Persist a versioned artefact bundle in models/registry/<version>/."""
    version_dir = get_registry_dir() / version
    version_dir.mkdir(parents=True, exist_ok=True)

    meta_out = {
        **metadata,
        "all_metrics": metadata.get("all_metrics", metrics),
        "model_version": version,
        "training_date": metadata.get(
            "training_date",
            datetime.datetime.now(tz=datetime.UTC).isoformat(),
        ),
    }

    joblib.dump(model, version_dir / cfg.BEST_MODEL_FILE.name)
    calibrated_path = version_dir / cfg.CALIBRATED_MODEL_FILE.name
    if calibrated_model is None:
        calibrated_path.unlink(missing_ok=True)
    else:
        joblib.dump(calibrated_model, calibrated_path)
    joblib.dump(pipeline, version_dir / cfg.PREPROCESSING_PIPELINE_FILE.name)

    with open(version_dir / cfg.FEATURE_LIST_FILE.name, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    with open(version_dir / cfg.MODEL_METADATA_FILE.name, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    with open(version_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if make_champion:
        promote_version(version)

    return version_dir


def get_champion_pointer() -> dict[str, Any] | None:
    """Read `models/registry/champion.json` if present."""
    pointer_file = get_champion_pointer_file()
    if not pointer_file.exists():
        return None
    with open(pointer_file, encoding="utf-8") as f:
        return json.load(f)


def get_champion_dir() -> Path | None:
    """Return the version directory referenced by `champion.json` if it exists."""
    pointer = get_champion_pointer()
    if not pointer or "champion_version" not in pointer:
        return None
    v_dir = get_registry_dir() / str(pointer["champion_version"])
    return v_dir if v_dir.exists() else None


def promote_version(version: str) -> dict[str, Any]:
    """Point `champion.json` to an existing registered model version and clear caches."""
    v_dir = get_registry_dir() / version
    if not v_dir.exists():
        raise FileNotFoundError(f"Model version '{version}' not found in {get_registry_dir()}.")

    meta_file = v_dir / cfg.MODEL_METADATA_FILE.name
    model_name = "Unknown"
    if meta_file.exists():
        with open(meta_file, encoding="utf-8") as f:
            model_name = json.load(f).get("best_model_name", "Unknown")

    pointer = {
        "champion_version": version,
        "model_name": model_name,
        "updated_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
    }
    get_registry_dir().mkdir(parents=True, exist_ok=True)
    with open(get_champion_pointer_file(), "w", encoding="utf-8") as f:
        json.dump(pointer, f, indent=2)

    # Clear runtime caches so API/predict pick up the newly promoted version immediately
    from src import api, predict

    predict._artefact_cache.clear()
    api._artefacts_cache.clear()
    return pointer
