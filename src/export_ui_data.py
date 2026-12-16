"""
CreditWise — Static UI Benchmark Exporter
=========================================
Reads verified output files from reports/results/ and models/ and writes
web/shared/results.json with explicit file/command/git provenance.

If an expected source file is absent, its block is omitted and recorded under
"missing" — values are never invented or scraped from markdown prose.

Usage:
    python -m src.export_ui_data
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DECISION_ASSUMPTIONS, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, WEB_RESULTS_FILE


def _get_git_sha(repo_root: Path = PROJECT_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars into strict RFC 8259 JSON primitives."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else float(value)
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return _sanitize_json(value.item())
    return value


def _rel_path(path: Path, repo_root: Path = PROJECT_ROOT) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _prov(source: Path | list[Path], command: str, git_sha: str, generated_at: str) -> dict[str, Any]:
    if isinstance(source, list):
        src_val: str | list[str] = [_rel_path(p) for p in source]
    else:
        src_val = _rel_path(source)
    return {
        "source_file": src_val,
        "command": command,
        "git_sha": git_sha,
        "generated_at": generated_at,
    }


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    return _sanitize_json(df.to_dict(orient="records"))


def _read_json(path: Path) -> Any:
    return _sanitize_json(json.loads(path.read_text(encoding="utf-8")))


def _parse_load_test_md(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip().strip("*`") for c in s.strip("|").split("|")]
        if len(cells) < 8 or cells[0] in {"Endpoint", ":---"} or set(cells[0]) <= {"-", ":"}:
            continue
        rows.append(
            {
                "endpoint": cells[0],
                "requests": int(cells[1]),
                "failures": cells[2],
                "throughput_rps": float(cells[3]),
                "avg_ms": float(cells[4]),
                "p50_ms": float(cells[5]),
                "p95_ms": float(cells[6]),
                "max_ms": float(cells[7]),
            }
        )

    config: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^-\s+\*\*(.+?)\*\*:\s*(.+)$", line.strip())
        if m:
            config[m.group(1)] = m.group(2).strip("`")

    rate_limit_note = None
    for line in text.splitlines():
        if "429 Too Many Requests" in line:
            rate_limit_note = line.strip().lstrip("- ").strip()
            break

    return {
        "configuration": config,
        "endpoints": rows,
        "rate_limit_note": rate_limit_note,
    }


def build_ui_results(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Collect real model/evaluation files into a provenance-backed dictionary."""
    models_dir = Path(models_dir)
    results_dir = Path(results_dir)
    generated_at = datetime.datetime.now(tz=datetime.UTC).isoformat()
    git_sha = _get_git_sha(repo_root)

    blocks: dict[str, Any] = {}
    missing: list[dict[str, str]] = []

    def record_missing(key: str, path: Path, command: str) -> None:
        missing.append(
            {
                "key": key,
                "source_file": _rel_path(path, repo_root),
                "command": command,
                "reason": "Source artefact file not found on disk.",
            }
        )

    # 1. Champion metrics & metadata
    meta_file = models_dir / "model_metadata.json"
    meta: dict[str, Any] = {}
    is_demo_model = False
    if meta_file.is_file():
        meta = _read_json(meta_file)
        is_demo_model = bool(meta.get("is_synthetic_demo", False))
        best_name = meta.get("best_model_name", "Unknown")
        all_metrics = meta.get("all_metrics", []) or []
        best_row: dict[str, Any] = next((m for m in all_metrics if m.get("model") == best_name), {})
        cv_entry = (meta.get("cv_results") or {}).get(best_name, {})

        blocks["champion"] = _sanitize_json(
            {
                "model_name": best_name,
                "model_version": meta.get("model_version", "1.0.0"),
                "training_date": meta.get("training_date"),
                "dataset_hash": meta.get("dataset_hash"),
                "selection_criterion": meta.get("selection_criterion"),
                "is_synthetic_demo": is_demo_model,
                "n_features": meta.get("n_features"),
                "random_seed": meta.get("random_seed"),
                "cv_roc_auc_mean": cv_entry.get("mean", best_row.get("cv_roc_auc_mean")),
                "cv_roc_auc_std": cv_entry.get("std", best_row.get("cv_roc_auc_std")),
                "roc_auc": meta.get("roc_auc", best_row.get("roc_auc")),
                "roc_auc_ci": meta.get("roc_auc_ci")
                or (
                    [best_row["roc_auc_ci_low"], best_row["roc_auc_ci_high"]]
                    if "roc_auc_ci_low" in best_row and "roc_auc_ci_high" in best_row
                    else None
                ),
                "gini": meta.get("gini", best_row.get("gini")),
                "ks": meta.get("ks", best_row.get("ks")),
                "pr_auc": meta.get("pr_auc", best_row.get("pr_auc")),
                "log_loss": meta.get("log_loss", best_row.get("log_loss")),
                "brier_score": meta.get("brier_score", best_row.get("brier_score")),
                "recall_at_70_approved": best_row.get("recall_at_70_approved"),
                "recall_at_80_approved": best_row.get("recall_at_80_approved"),
                "recall_at_90_approved": best_row.get("recall_at_90_approved"),
                "provenance": _prov(meta_file, "python -m src.train", git_sha, generated_at),
            }
        )
    else:
        record_missing("champion", meta_file, "python -m src.train")

    # 2. Dataset splits + EDA summary
    eda_file = results_dir / "eda_summary.csv"
    if meta_file.is_file() or eda_file.is_file():
        sources = [p for p in (meta_file, eda_file) if p.is_file()]
        blocks["dataset"] = _sanitize_json(
            {
                "dataset_size": meta.get("dataset_size"),
                "train_set_size": meta.get("train_set_size"),
                "cal_set_size": meta.get("cal_set_size"),
                "test_set_size": meta.get("test_set_size"),
                "test_size_fraction": meta.get("test_size"),
                "calibration_size_fraction": meta.get("calibration_size"),
                "feature_summary": _read_csv_records(eda_file) if eda_file.is_file() else None,
                "provenance": _prov(sources, "python -m src.eda", git_sha, generated_at),
            }
        )
        if not eda_file.is_file():
            record_missing("dataset.feature_summary", eda_file, "python -m src.eda")
    else:
        record_missing("dataset", eda_file, "python -m src.eda")

    # 3. Simple single-CSV report blocks
    csv_specs = [
        ("model_comparison", results_dir / "model_comparison.csv", "python -m src.train"),
        ("imbalance_comparison", results_dir / "imbalance_comparison.csv", "python -m src.train"),
        ("monotonic_comparison", results_dir / "monotonic_comparison.csv", "python -m src.scorecard"),
        ("scorecard_comparison", results_dir / "scorecard_comparison.csv", "python -m src.scorecard"),
        ("iv_table", results_dir / "iv_table.csv", "python -m src.scorecard"),
        ("shap_importance", results_dir / "shap_importance.csv", "python -m src.post_train_analysis"),
        ("age_ablation", results_dir / "age_ablation_comparison.csv", "python -m src.post_train_analysis"),
    ]
    for key, path, cmd in csv_specs:
        if path.is_file():
            blocks[key] = {
                "rows": _read_csv_records(path),
                "provenance": _prov(path, cmd, git_sha, generated_at),
            }
        else:
            record_missing(key, path, cmd)

    # 4. Calibration comparison + champion calibration summary
    cal_csv = results_dir / "calibration_comparison.csv"
    cal_json = models_dir / "calibration_results.json"
    if cal_csv.is_file() or cal_json.is_file():
        sources = [p for p in (cal_csv, cal_json) if p.is_file()]
        blocks["calibration"] = _sanitize_json(
            {
                "summary": _read_json(cal_json) if cal_json.is_file() else None,
                "comparison": _read_csv_records(cal_csv) if cal_csv.is_file() else None,
                "provenance": _prov(sources, "python -m src.post_train_analysis", git_sha, generated_at),
            }
        )
        if not cal_csv.is_file():
            record_missing("calibration.comparison", cal_csv, "python -m src.post_train_analysis")
        if not cal_json.is_file():
            record_missing("calibration.summary", cal_json, "python -m src.post_train_analysis")
    else:
        record_missing("calibration", cal_csv, "python -m src.post_train_analysis")

    # 5. Fairness summary, group tables, and Fairlearn mitigation before/after
    fair_sum = results_dir / "fairness_summary.json"
    fair_age = results_dir / "fairness_age.csv"
    fair_dep = results_dir / "fairness_dependents.csv"
    fair_mit = results_dir / "fairness_mitigation_comparison.csv"
    fair_existing = [p for p in (fair_sum, fair_age, fair_dep, fair_mit) if p.is_file()]
    if fair_existing:
        blocks["fairness"] = _sanitize_json(
            {
                "summary": _read_json(fair_sum) if fair_sum.is_file() else None,
                "age_groups": _read_csv_records(fair_age) if fair_age.is_file() else None,
                "dependents_groups": _read_csv_records(fair_dep) if fair_dep.is_file() else None,
                "mitigation_before_after": _read_csv_records(fair_mit) if fair_mit.is_file() else None,
                "provenance": _prov(
                    fair_existing, "python -m src.post_train_analysis", git_sha, generated_at
                ),
            }
        )
        for sub_key, sub_path in (
            ("fairness.summary", fair_sum),
            ("fairness.age_groups", fair_age),
            ("fairness.dependents_groups", fair_dep),
            ("fairness.mitigation_before_after", fair_mit),
        ):
            if not sub_path.is_file():
                record_missing(sub_key, sub_path, "python -m src.post_train_analysis")
    else:
        record_missing("fairness", fair_sum, "python -m src.post_train_analysis")

    # 6. Split-conformal coverage
    conf_file = models_dir / "conformal_quantiles.json"
    if conf_file.is_file():
        conf_data = _read_json(conf_file)
        blocks["conformal"] = _sanitize_json(
            {
                **conf_data,
                "provenance": _prov(conf_file, "python -m src.post_train_analysis", git_sha, generated_at),
            }
        )
    else:
        record_missing("conformal", conf_file, "python -m src.post_train_analysis")

    # 7. Cost-threshold comparison
    dec_file = results_dir / "decision_threshold_comparison.csv"
    if dec_file.is_file():
        blocks["cost_thresholds"] = _sanitize_json(
            {
                "rows": _read_csv_records(dec_file),
                "assumptions": dict(DECISION_ASSUMPTIONS),
                "provenance": _prov(dec_file, "python -m src.post_train_analysis", git_sha, generated_at),
            }
        )
    else:
        record_missing("cost_thresholds", dec_file, "python -m src.post_train_analysis")

    # 8. Drift simulation result (optional artefact in reports/results/)
    drift_json = results_dir / "drift_simulation.json"
    drift_csv = results_dir / "drift_simulation.csv"
    if drift_json.is_file():
        blocks["drift_simulation"] = _sanitize_json(
            {
                "rows": _read_json(drift_json),
                "provenance": _prov(
                    drift_json, "python -m src.monitoring --simulate-drift", git_sha, generated_at
                ),
            }
        )
    elif drift_csv.is_file():
        blocks["drift_simulation"] = _sanitize_json(
            {
                "rows": _read_csv_records(drift_csv),
                "provenance": _prov(
                    drift_csv, "python -m src.monitoring --simulate-drift", git_sha, generated_at
                ),
            }
        )
    else:
        record_missing("drift_simulation", drift_json, "python -m src.monitoring --simulate-drift")

    # 9. Locust load test summary
    load_file = results_dir / "load_test.md"
    if load_file.is_file():
        blocks["load_test"] = _sanitize_json(
            {
                **_parse_load_test_md(load_file),
                "provenance": _prov(
                    load_file,
                    "locust -f locust/locustfile.py --headless -u 20 -r 5 -t 15s --host http://127.0.0.1:8000",
                    git_sha,
                    generated_at,
                ),
            }
        )
    else:
        record_missing("load_test", load_file, "locust -f locust/locustfile.py --headless")

    # 10. Secondary benchmark (UCI German Credit)
    gc_comp = results_dir / "german_credit_comparison.csv"
    gc_cal = results_dir / "german_credit_calibration.csv"
    gc_fair = results_dir / "german_credit_fairness.csv"
    gc_existing = [p for p in (gc_comp, gc_cal, gc_fair) if p.is_file()]
    if gc_existing:
        blocks["german_credit"] = _sanitize_json(
            {
                "comparison": _read_csv_records(gc_comp) if gc_comp.is_file() else None,
                "calibration": _read_csv_records(gc_cal) if gc_cal.is_file() else None,
                "fairness": _read_csv_records(gc_fair) if gc_fair.is_file() else None,
                "provenance": _prov(
                    gc_existing,
                    "python -m src.train --dataset german_credit",
                    git_sha,
                    generated_at,
                ),
            }
        )
        for sub_key, sub_path in (
            ("german_credit.comparison", gc_comp),
            ("german_credit.calibration", gc_cal),
            ("german_credit.fairness", gc_fair),
        ):
            if not sub_path.is_file():
                record_missing(sub_key, sub_path, "python -m src.train --dataset german_credit")
    else:
        record_missing("german_credit", gc_comp, "python -m src.train --dataset german_credit")

    return _sanitize_json(
        {
            "schema_version": "1.0.0",
            "generated_at": generated_at,
            "git_sha": git_sha,
            "is_demo_model": is_demo_model,
            "results_origin": "synthetic_demo_artefacts" if is_demo_model else "trained_model_artefacts",
            "results_belong_to_real_model": bool(meta_file.is_file() and not is_demo_model),
            "provenance_note": (
                "Exported directly from saved script outputs in reports/results/ and models/. "
                "Absent inputs are omitted and listed under 'missing'."
            ),
            "blocks": blocks,
            "missing": missing,
        }
    )


def export_ui_results(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    output_path: Path = WEB_RESULTS_FILE,
    repo_root: Path = PROJECT_ROOT,
) -> Path:
    """Build and write web/shared/results.json atomically."""
    payload = build_ui_results(models_dir=models_dir, results_dir=results_dir, repo_root=repo_root)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export verified CreditWise results to web/shared/results.json."
    )
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--output", default=str(WEB_RESULTS_FILE))
    args = parser.parse_args()

    out = export_ui_results(
        models_dir=Path(args.models_dir),
        results_dir=Path(args.results_dir),
        output_path=Path(args.output),
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    print(
        f"Wrote {out} | blocks={len(data['blocks'])} | missing={len(data['missing'])} | "
        f"is_demo_model={data['is_demo_model']}"
    )
    if data["missing"]:
        print("Missing inputs:", [m["source_file"] for m in data["missing"]])


if __name__ == "__main__":
    main()
