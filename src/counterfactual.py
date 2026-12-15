"""
CreditWise — Constrained-Search Counterfactual Explanations & Recourse
======================================================================
Generates minimal-cost, actionable counterfactual profiles for applicants
whose predicted risk exceeds the target threshold.

Uses per-feature mutability, valid bounds, and actionability costs (e.g.,
cheaper to reduce revolving utilization or cure past-due counts than to
increase income; age and NumberOfDependents are strictly immutable).
"""

import copy
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED
from src.feature_engineering import engineer_features, get_all_feature_names

# Per-feature mutability, valid ranges, and normalized actionability costs
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "age": {"mutable": False},
    "NumberOfDependents": {"mutable": False},
    "NumberOfOpenCreditLinesAndLoans": {"mutable": False},
    "NumberRealEstateLoansOrLines": {"mutable": False},
    "RevolvingUtilizationOfUnsecuredLines": {
        "mutable": True,
        "min": 0.0,
        "max": 50.0,
        "direction": "decrease",
        "unit_cost": 1.0,
        "scale": 1.0,
    },
    "NumberOfTime30-59DaysPastDueNotWorse": {
        "mutable": True,
        "min": 0,
        "max": 50,
        "direction": "decrease",
        "unit_cost": 1.2,
        "scale": 1.0,
        "is_int": True,
    },
    "NumberOfTime60-89DaysPastDueNotWorse": {
        "mutable": True,
        "min": 0,
        "max": 50,
        "direction": "decrease",
        "unit_cost": 1.4,
        "scale": 1.0,
        "is_int": True,
    },
    "NumberOfTimes90DaysLate": {
        "mutable": True,
        "min": 0,
        "max": 50,
        "direction": "decrease",
        "unit_cost": 1.6,
        "scale": 1.0,
        "is_int": True,
    },
    "DebtRatio": {
        "mutable": True,
        "min": 0.0,
        "max": 50.0,
        "direction": "decrease",
        "unit_cost": 2.0,
        "scale": 1.0,
    },
    "MonthlyIncome": {
        "mutable": True,
        "min": 0.0,
        "max": 500000.0,
        "direction": "increase",
        "unit_cost": 3.5,
        "scale": 5000.0,
    },
}


def _profile_cost(orig: dict[str, Any], cand: dict[str, Any]) -> float:
    cost = 0.0
    for feat, spec in FEATURE_SPECS.items():
        if not spec.get("mutable"):
            continue
        v0 = float(orig.get(feat, 0.0) or 0.0)
        v1 = float(cand.get(feat, 0.0) or 0.0)
        delta = abs(v1 - v0) / spec.get("scale", 1.0)
        cost += spec["unit_cost"] * delta
    return float(cost)


def _batch_predict_probs(
    profiles: list[dict[str, Any]],
    pipeline: Pipeline,
    model: Any,
    feature_names: list[str],
) -> np.ndarray:
    df = pd.DataFrame(profiles)
    df_eng = engineer_features(df)[feature_names]
    X_tf = pipeline.transform(df_eng)
    return np.clip(model.predict_proba(X_tf)[:, 1], 0.0, 1.0)


def generate_counterfactual_recourse(
    model: Any,
    raw_input: dict[str, Any],
    pipeline: Pipeline,
    target_threshold: float = 0.28,
    max_iterations: int = 25,
) -> dict[str, Any]:
    """Find a minimal-cost constrained counterfactual reaching prob <= target_threshold."""
    from src.predict import predict_single

    feature_names = get_all_feature_names()
    base_res = predict_single(raw_input, pipeline=pipeline, model=model, feature_names=feature_names)
    base_prob = float(base_res["probability"])

    if base_prob <= target_threshold:
        return {
            "original_probability": base_prob,
            "original_probability_pct": round(base_prob * 100, 2),
            "target_probability": target_threshold,
            "counterfactual_probability": base_prob,
            "counterfactual_probability_pct": round(base_prob * 100, 2),
            "risk_reduction_pp": 0.0,
            "absolute_change_pp": 0.0,
            "relative_change_pct": 0.0,
            "total_cost": 0.0,
            "is_recourse_found": True,
            "already_eligible": True,
            "actionable_steps": ["Applicant profile already meets low-risk underwriting criteria."],
            "modified_profile": dict(raw_input),
            "delta_table": [],
            "disclaimer": (
                "This is a hypothetical model-based scenario, not a financial recommendation "
                "or a guarantee of an improved real-world credit outcome."
            ),
        }

    # Generate constrained candidate perturbations (greedy single-step + random multi-feature search)
    rng = np.random.default_rng(RANDOM_SEED)
    candidates: list[dict[str, Any]] = []

    def _valid_step(prof: dict[str, Any], feat: str, new_val: float) -> dict[str, Any]:
        spec = FEATURE_SPECS[feat]
        clamped = max(spec["min"], min(spec["max"], new_val))
        if spec.get("is_int"):
            clamped = int(round(clamped))
        c = copy.deepcopy(prof)
        c[feat] = clamped
        return c

    # 1. Single-feature grid candidates
    for feat, spec in FEATURE_SPECS.items():
        if not spec.get("mutable"):
            continue
        cur = float(raw_input.get(feat, 0.0) or 0.0)
        if spec["direction"] == "decrease" and cur > spec["min"]:
            for frac in (0.75, 0.50, 0.25, 0.0):
                candidates.append(_valid_step(raw_input, feat, cur * frac))
        elif spec["direction"] == "increase":
            base_inc = cur if cur > 0 else 2000.0
            for mult in (1.15, 1.30, 1.50, 2.0):
                candidates.append(_valid_step(raw_input, feat, base_inc * mult))

    # 2. Multi-feature constrained random search (bounded & immutable-safe)
    n_random = max(40, max_iterations * 3)
    for _ in range(n_random):
        cand = copy.deepcopy(raw_input)
        for feat, spec in FEATURE_SPECS.items():
            if not spec.get("mutable"):
                continue
            cur = float(cand.get(feat, 0.0) or 0.0)
            if rng.random() < 0.65:
                if spec["direction"] == "decrease" and cur > spec["min"]:
                    new_v = cur * float(rng.uniform(0.0, 0.85))
                    cand = _valid_step(cand, feat, new_v)
                elif spec["direction"] == "increase":
                    base_inc = cur if cur > 0 else 2000.0
                    new_v = base_inc * float(rng.uniform(1.05, 1.75))
                    cand = _valid_step(cand, feat, new_v)
        candidates.append(cand)

    probs = _batch_predict_probs(candidates, pipeline, model, feature_names)
    costs = np.array([_profile_cost(raw_input, c) for c in candidates])

    feasible_idx = np.where(probs <= target_threshold)[0]
    if len(feasible_idx) > 0:
        best_idx = int(feasible_idx[np.argmin(costs[feasible_idx])])
        recourse_found = True
    else:
        best_idx = int(np.argmin(probs))
        recourse_found = False

    best_profile = candidates[best_idx]
    best_prob = float(probs[best_idx])
    best_cost = round(float(costs[best_idx]), 4)

    # Enforce strict immutability
    for feat, spec in FEATURE_SPECS.items():
        if not spec.get("mutable") and feat in raw_input:
            best_profile[feat] = raw_input[feat]

    steps = []
    delta_table = []
    for k in raw_input:
        orig_v = raw_input.get(k)
        mod_v = best_profile.get(k)
        if orig_v != mod_v:
            direction = "Reduced" if float(mod_v or 0) < float(orig_v or 0) else "Increased"
            delta_table.append(
                {
                    "Feature": k,
                    "Original": f"{orig_v:,.2f}" if isinstance(orig_v, (int, float)) else str(orig_v),
                    "Target Recourse": f"{mod_v:,.2f}" if isinstance(mod_v, (int, float)) else str(mod_v),
                    "Change Direction": direction,
                }
            )
            steps.append(
                {
                    "feature": k,
                    "action": f"{direction} {k} from {orig_v} to {mod_v}.",
                    "impact": f"Cost: {FEATURE_SPECS.get(k, {}).get('unit_cost', 1.0):.1f}",
                }
            )

    abs_change_pp = round((best_prob - base_prob) * 100, 2)
    rel_change_pct = round(((best_prob - base_prob) / base_prob) * 100, 1) if base_prob > 0 else 0.0

    return {
        "original_probability": base_prob,
        "original_probability_pct": round(base_prob * 100, 2),
        "target_probability": target_threshold,
        "counterfactual_probability": best_prob,
        "counterfactual_probability_pct": round(best_prob * 100, 2),
        "risk_reduction_pp": round((base_prob - best_prob) * 100, 2),
        "absolute_change_pp": abs_change_pp,
        "relative_change_pct": rel_change_pct,
        "total_cost": best_cost,
        "is_recourse_found": recourse_found,
        "already_eligible": False,
        "actionable_steps": steps,
        "modified_profile": best_profile,
        "delta_table": delta_table,
        "disclaimer": (
            "This is a hypothetical model-based scenario, not a financial recommendation "
            "or a guarantee of an improved real-world credit outcome."
        ),
    }
