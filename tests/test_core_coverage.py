"""Meaningful behavioral & smoke tests for calibration, data_loader, preprocessing, fairness, evaluate, train, eda, and post_train_analysis."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.calibration import (
    calibrate_model,
    compare_calibration,
    compare_calibration_methods,
    save_calibrated_model,
)
from src.config import TARGET_COLUMN
from src.data_loader import clean_raw_data, get_dataset_summary, load_raw_data
from src.eda import run_eda
from src.evaluate import (
    build_comparison_table,
    compute_ks_statistic,
    compute_metrics,
    compute_recall_at_approval_rates,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    save_comparison_table,
)
from src.fairness import (
    compute_fairness_summary,
    compute_group_metrics,
    create_age_groups,
    create_dependent_groups,
    run_fairness_analysis,
)
from src.post_train_analysis import run_post_train_analysis
from src.preprocessing import build_preprocessing_pipeline, fit_pipeline, split_data
from src.train import cross_validate_models, get_baseline_models, select_best_model_by_cv


def test_cv_fits_imputation_only_on_fold_training_rows(monkeypatch):
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import cross_val_score

    observed = []
    original = SimpleImputer.fit

    def capture(self, X, y=None):
        observed.append(len(X))
        return original(self, X, y)

    def serial_cv(*args, **kwargs):
        kwargs["n_jobs"] = 1
        return cross_val_score(*args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", capture)
    monkeypatch.setattr("src.train.cross_val_score", serial_cv)
    X = np.arange(60, dtype=float).reshape(30, 2)
    X[::4, 0] = np.nan
    cross_validate_models({"LR": LogisticRegression()}, X, np.arange(30) % 2, cv_folds=3)
    assert observed == [20, 20, 20]


def _make_raw_synthetic_df(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    late_30 = rng.choice([0, 1, 2], size=n_rows, p=[0.8, 0.15, 0.05])
    late_60 = rng.choice([0, 1], size=n_rows, p=[0.9, 0.1])
    late_90 = rng.choice([0, 1], size=n_rows, p=[0.92, 0.08])
    util = np.clip(rng.beta(1.5, 4.0, size=n_rows) * 1.4, 0.0, 2.0)
    debt = np.clip(rng.exponential(0.4, size=n_rows), 0.0, 4.0)
    income = np.where(rng.random(n_rows) < 0.1, np.nan, rng.uniform(2000, 12000, size=n_rows))
    age = rng.integers(21, 78, size=n_rows)
    deps = np.where(rng.random(n_rows) < 0.05, np.nan, rng.integers(0, 4, size=n_rows))
    logit = -2.2 + 1.5 * util + 1.0 * (late_30 + late_60 + 2 * late_90) + 0.3 * debt - 0.02 * age
    probs = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_rows) < probs).astype(int)
    # Guarantee both classes have enough samples for stratified splits
    target[:20] = 1
    target[20:40] = 0
    return pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30,
            "DebtRatio": debt,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 16, size=n_rows),
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": rng.integers(0, 4, size=n_rows),
            "NumberOfTime60-89DaysPastDueNotWorse": late_60,
            "NumberOfDependents": deps,
            TARGET_COLUMN: target,
        }
    )


def test_calibration_selection_monotonicity_and_bounds(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(450, 4))
    logits = 1.4 * X[:, 0] - 0.8 * X[:, 1]
    y = (rng.random(450) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)

    base = LogisticRegression(random_state=42).fit(X[:200], y[:200])
    best_cal, report = compare_calibration_methods(
        base,
        X[200:350],
        y[200:350],
        X[350:],
        y[350:],
        model_name="LR-Test",
        save_dir=tmp_path,
    )
    assert report["best_method"] in ("isotonic", "sigmoid")
    _, flipped = compare_calibration_methods(
        base, X[200:350], y[200:350], X[350:], 1 - y[350:], model_name="Flipped", save_dir=tmp_path
    )
    assert report["calibration_applied"] == flipped["calibration_applied"]
    assert report["calibration_applied"] == (report["cv_brier_gain"] > 0.001)
    probs = best_cal.predict_proba(X[350:])[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Monotonicity check: sorting by raw score yields non-decreasing calibrated probabilities
    raw_scores = base.predict_proba(X[350:])[:, 1]
    order = np.argsort(raw_scores)
    sorted_cal = probs[order]
    assert np.all(np.diff(sorted_cal) >= -1e-9)

    cal_iso = calibrate_model(base, X[200:350], y[200:350], method="isotonic")
    comp = compare_calibration(base, cal_iso, X[350:], y[350:], model_name="LR-Test", save_dir=tmp_path)
    assert "brier_raw" in comp and "brier_calibrated" in comp
    save_calibrated_model(cal_iso, path=tmp_path / "cal.joblib")
    assert (tmp_path / "cal.joblib").exists()


def test_data_loader_cleaning_and_no_imputation_leakage(tmp_path):
    df_raw = _make_raw_synthetic_df(n_rows=30)
    # Inject duplicate row and 96/98 sentinel codes
    df_raw = pd.concat([df_raw, df_raw.iloc[[0]]], ignore_index=True)
    df_raw.loc[0, "NumberOfTime30-59DaysPastDueNotWorse"] = 96
    df_raw.loc[1, "NumberOfTime60-89DaysPastDueNotWorse"] = 98
    df_raw.loc[2, "NumberOfTimes90DaysLate"] = 96

    csv_path = tmp_path / "sample.csv"
    df_with_idx = df_raw.copy()
    df_with_idx.insert(0, "Unnamed: 0", range(1, len(df_with_idx) + 1))
    df_with_idx.to_csv(csv_path, index=False)

    loaded = load_raw_data(csv_path)
    assert "Unnamed: 0" not in loaded.columns
    summary = get_dataset_summary(loaded)
    assert summary["duplicate_rows"] >= 0

    cleaned = clean_raw_data(loaded)
    assert pd.isna(cleaned.loc[0, "NumberOfTime30-59DaysPastDueNotWorse"])
    assert pd.isna(cleaned.loc[1, "NumberOfTime60-89DaysPastDueNotWorse"])
    assert pd.isna(cleaned.loc[2, "NumberOfTimes90DaysLate"])

    # Missing schema column raises ValueError
    bad_csv = tmp_path / "bad.csv"
    loaded.drop(columns=["age"]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError):
        load_raw_data(bad_csv)

    # Leakage check: extreme test income must NOT affect training imputer median
    X = pd.DataFrame({"MonthlyIncome": [1000.0, 2000.0, 3000.0, np.nan], "age": [30, 40, 50, 60]})
    X_test = pd.DataFrame({"MonthlyIncome": [1_000_000.0, np.nan], "age": [25, 35]})
    pipe = build_preprocessing_pipeline(scale_features=False)
    X_tr_tf, X_te_tf, fitted_pipe = fit_pipeline(pipe, X, X_test)
    # Training median of [1000, 2000, 3000] is 2000.0 (not pulled up by 1,000,000 in X_test)
    assert X_tr_tf[3, 0] == pytest.approx(2000.0)
    assert X_te_tf[1, 0] == pytest.approx(2000.0)

    X_s_tr, X_s_te, y_s_tr, y_s_te = split_data(cleaned, test_size=0.2)
    assert len(X_s_tr) + len(X_s_te) == len(cleaned)


def test_fairness_hand_computed_toy_and_consistent_threshold(tmp_path):
    y_true = np.tile(np.array([1, 0, 1, 0, 1, 0, 0, 0]), 3)
    y_prob = np.tile(np.array([0.8, 0.6, 0.2, 0.1, 0.9, 0.2, 0.1, 0.1]), 3)
    groups = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B"] * 3, name="Group")

    # At threshold=0.5 (replicated 3x -> 12 samples/group):
    # Group A: sel_rate=0.5, TPR=0.5; Group B: sel_rate=0.25, TPR=1.0
    y_pred = (y_prob >= 0.5).astype(int)
    df_grp = compute_group_metrics(y_true, y_pred, y_prob, groups, "Group", threshold=0.5, n_bootstrap=50)
    row_a = df_grp[df_grp["Group"] == "A"].iloc[0]
    row_b = df_grp[df_grp["Group"] == "B"].iloc[0]
    assert row_a["selection_rate"] == pytest.approx(0.5)
    assert row_b["selection_rate"] == pytest.approx(0.25)
    assert row_a["recall (TPR)"] == pytest.approx(0.5)
    assert row_b["recall (TPR)"] == pytest.approx(1.0)
    assert (df_grp["threshold"] == 0.5).all()

    summary = compute_fairness_summary(df_grp)
    assert summary["demographic_parity_difference"] == pytest.approx(0.25)
    assert summary["demographic_parity_ratio"] == pytest.approx(0.5)
    assert summary["equal_opportunity_difference"] == pytest.approx(0.5)

    ages = create_age_groups(pd.Series([25, 45, 70]))
    deps = create_dependent_groups(pd.Series([0, 2, np.nan]))
    assert list(ages.astype(str)) == ["Under 30", "30-60", "Over 60"]
    assert len(deps) == 3

    X_fair = pd.DataFrame(
        {
            "age": [25, 28, 40, 45, 65, 70, 72, 75] * 3,
            "NumberOfDependents": [0, 1, 2, 0, 1, 2, 0, 1] * 3,
        }
    )
    res = run_fairness_analysis(X_fair, y_true, y_pred, y_prob, save_dir=tmp_path)
    assert "age" in res and (tmp_path / "fairness_age_group.png").exists()


def test_evaluate_gini_ks_and_plots(tmp_path):
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9])
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = compute_metrics("Toy", y_true, y_pred, y_prob, compute_ci=False)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(2.0 * metrics["roc_auc"] - 1.0)
    assert compute_ks_statistic(y_true, y_prob) == pytest.approx(1.0)
    rec = compute_recall_at_approval_rates(y_true, y_prob, approval_rates=(0.5,))
    assert len(rec) == 1 and next(iter(rec.values())) == pytest.approx(1.0)

    df_comp = build_comparison_table([metrics])
    save_comparison_table(df_comp, path=tmp_path / "comp.csv")
    assert (tmp_path / "comp.csv").exists()
    plot_confusion_matrix("Toy", y_true, y_pred, save_dir=tmp_path)
    plot_dict = {"Toy": {"y_prob": y_prob, "roc_auc": 1.0, "pr_auc": 1.0}}
    plot_roc_curves(plot_dict, y_true, save_dir=tmp_path)
    plot_pr_curves(plot_dict, y_true, save_dir=tmp_path)
    plot_calibration_curves(plot_dict, y_true, save_dir=tmp_path)
    assert (tmp_path / "roc_curves_comparison.png").exists()


def test_train_selection_uses_cv_only_and_never_test_set():
    sig = inspect.signature(select_best_model_by_cv)
    assert list(sig.parameters.keys()) == ["cv_results"]
    chosen = select_best_model_by_cv(
        {"ModelA": {"mean": 0.81, "std": 0.01}, "ModelB": {"mean": 0.86, "std": 0.01}}
    )
    assert chosen == "ModelB"

    models = get_baseline_models()
    assert "XGBoost (Unweighted)" in models
    rng = np.random.default_rng(42)
    X_syn = rng.normal(size=(90, 5))
    y_syn = (X_syn[:, 0] > 0).astype(int)
    cv_res = cross_validate_models({"LR": LogisticRegression(random_state=42)}, X_syn, y_syn, cv_folds=3)
    assert "LR" in cv_res and 0.0 <= cv_res["LR"]["mean"] <= 1.0


def test_eda_and_post_train_analysis_smoke(tmp_path, monkeypatch):
    df_syn = _make_raw_synthetic_df(n_rows=600, seed=42)
    fig_dir = tmp_path / "figures"
    res_dir = tmp_path / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Smoke test run_eda on synthetic data inside tmp_path
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.eda.load_raw_data", lambda *a, **kw: df_syn.copy())
    monkeypatch.setattr("src.eda.FIGURES_DIR", fig_dir)
    run_eda()
    assert (tmp_path / "reports" / "results" / "eda_summary.csv").exists()
    assert any(fig_dir.glob("*.png"))

    # Smoke test run_post_train_analysis on synthetic data using session models
    monkeypatch.setattr("src.data_loader.load_raw_data", lambda *a, **kw: df_syn.copy())
    monkeypatch.setattr("src.post_train_analysis.RESULTS_DIR", res_dir)
    monkeypatch.setattr("src.calibration.FIGURES_DIR", fig_dir)
    monkeypatch.setattr("src.explainability.FIGURES_DIR", fig_dir)
    monkeypatch.setattr("src.fairness.FIGURES_DIR", fig_dir)
    monkeypatch.setattr("src.decision.FIGURES_DIR", fig_dir)
    monkeypatch.setattr(
        "src.post_train_analysis.CALIBRATION_RESULTS_FILE",
        res_dir / "calibration_results.json",
    )
    monkeypatch.setattr(
        "src.post_train_analysis.FAIRNESS_SUMMARY_FILE",
        res_dir / "fairness_summary.json",
    )
    monkeypatch.setattr(
        "src.post_train_analysis.CALIBRATION_COMPARISON_CSV",
        res_dir / "calibration_comparison.csv",
    )
    monkeypatch.setattr(
        "src.fairness.AGE_ABLATION_FILE",
        res_dir / "age_ablation_comparison.csv",
    )
    monkeypatch.setattr(
        "src.fairness.FAIRNESS_MITIGATION_FILE",
        res_dir / "fairness_mitigation_comparison.csv",
    )

    from src import config, registry

    # Exercise promotion without changing the session model or its reports.
    monkeypatch.setattr(registry, "get_registry_dir", lambda: tmp_path / "registry")
    monkeypatch.setattr(
        "src.post_train_analysis.REFERENCE_STATS_FILE", tmp_path / "reference_distribution.json"
    )
    meta_file = tmp_path / "model_metadata.json"
    meta = json.loads(config.MODEL_METADATA_FILE.read_text())
    meta["model_version"] = "test-final"
    meta_file.write_text(json.dumps(meta))
    monkeypatch.setattr("src.post_train_analysis.MODEL_METADATA_FILE", meta_file)
    monkeypatch.setattr("src.post_train_analysis.CALIBRATED_MODEL_FILE", tmp_path / "calibrated.joblib")
    monkeypatch.setattr(
        "src.post_train_analysis.CONFORMAL_QUANTILES_FILE", res_dir / "conformal_quantiles.json"
    )
    run_post_train_analysis()
    champion = registry.get_champion_dir()
    assert champion == tmp_path / "registry" / "test-final"
    calibration = json.loads((champion / "calibration_results.json").read_text())
    assert (champion / "calibrated_model.joblib").exists() == calibration["calibration_applied"]
    assert (champion / "conformal_quantiles.json").read_bytes() == (
        res_dir / "conformal_quantiles.json"
    ).read_bytes()
    assert (res_dir / "calibration_results.json").exists()
    assert (res_dir / "fairness_summary.json").exists()
    assert (res_dir / "shap_importance.csv").exists()
