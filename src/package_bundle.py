"""
CreditWise — Model & Dashboard Artefact Packager
=================================================
Creates a lightweight ZIP bundle containing all runtime model artefacts
(excluding large intermediate files like all_models.joblib and monitoring.db)
plus precomputed evaluation CSVs and figures for production deployment.

Usage:
    python -m src.package_bundle
    python -m src.package_bundle --output dist/creditwise_model_bundle.zip
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

from src.bootstrap import OPTIONAL_ARTEFACTS, REQUIRED_ARTEFACTS
from src.config import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR

# Limit exports to aggregate evaluation outputs. Exclude row-level SHAP plots.
REPORT_FILES = {
    "results": (
        "model_comparison.csv",
        "calibration_comparison.csv",
        "decision_threshold_comparison.csv",
        "fairness_summary.json",
        "fairness_age.csv",
        "fairness_dependents.csv",
        "fairness_mitigation_comparison.csv",
        "age_ablation_comparison.csv",
        "iv_table.csv",
        "scorecard_comparison.csv",
        "monotonic_comparison.csv",
        "shap_importance.csv",
        "imbalance_comparison.csv",
    ),
    "figures": (
        "roc_curves_comparison.png",
        "pr_curves_comparison.png",
        "calibration_comparison.png",
        "fairness_age_group.png",
        "fairness_dependents_group.png",
        "iv_importance.png",
        "profit_curve_calibration.png",
    ),
}


def build_model_bundle(output_path: Path) -> tuple[Path, str, list[str]]:
    """Package runtime model artefacts + evaluation reports into a single ZIP file."""
    missing = [name for name in REQUIRED_ARTEFACTS if not (MODELS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot package bundle — missing required model artefacts in {MODELS_DIR}: {missing}. "
            "Run `python -m src.train` and `python -m src.post_train_analysis` first."
        )

    reference = MODELS_DIR / "reference_distribution.json"
    if reference.exists():
        from src.monitoring import load_reference

        load_reference(reference)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    included: list[str] = []

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in REQUIRED_ARTEFACTS + OPTIONAL_ARTEFACTS:
            src_file = MODELS_DIR / name
            if src_file.exists():
                arcname = f"models/{name}"
                zf.write(src_file, arcname=arcname)
                included.append(arcname)

        for sub, files in REPORT_FILES.items():
            for name in files:
                item = REPORTS_DIR / sub / name
                if item.is_file() and not item.is_symlink():
                    arcname = f"reports/{sub}/{name}"
                    zf.write(item, arcname=arcname)
                    included.append(arcname)

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return output_path, sha256, included


def main() -> None:
    parser = argparse.ArgumentParser(description="Package CreditWise production model bundle.")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "dist" / "creditwise_model_bundle.zip"),
        help="Destination ZIP path (default: dist/creditwise_model_bundle.zip).",
    )
    args = parser.parse_args()
    out, digest, files = build_model_bundle(Path(args.output))
    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    print(f"Packaged {len(files)} files -> {out} ({size_mb:.2f} MB)")
    print(f"CREDITWISE_MODEL_SHA256={digest}")


if __name__ == "__main__":
    main()
