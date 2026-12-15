"""
CreditWise — Natural Language Plain-English Underwriter Narrative Generator
==========================================================================
Generates structured executive decision summaries, translating statistical
probabilities and SHAP local contributions into actionable, professional
credit underwriting narratives.
"""

from typing import Dict, Any, List, Optional


FEATURE_HUMAN_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit Card & Revolving Line Utilization",
    "age": "Borrower Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Short-Term Delinquencies (30–59 Days)",
    "DebtRatio": "Debt-to-Income Ratio",
    "MonthlyIncome": "Monthly Gross Income",
    "NumberOfOpenCreditLinesAndLoans": "Active Open Credit Lines & Loans",
    "NumberOfTimes90DaysLate": "Severe Delinquencies (90+ Days Late)",
    "NumberRealEstateLoansOrLines": "Mortgage & Real Estate Credit Lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "Mid-Term Delinquencies (60–89 Days)",
    "NumberOfDependents": "Household Dependents",
    "log_revolving_utilization": "Log Revolving Utilization",
    "log_debt_ratio": "Log Debt Ratio",
    "log_monthly_income": "Log Monthly Income",
    "total_past_due": "Total Past-Due Count (All Severities)",
    "has_past_due": "Prior Delinquency Indicator",
    "income_per_dependent": "Monthly Income per Dependent",
    "credit_line_density": "Credit Line Density (Lines / Credit Age)",
}


def generate_executive_narrative(
    applicant_data: Dict[str, Any],
    prediction_result: Dict[str, Any],
    shap_contributions: Optional[Dict[str, float]] = None,
    counterfactual_result: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Generates a comprehensive underwriter executive narrative report.

    Parameters
    ----------
    applicant_data : dict of input features
    prediction_result : dict from predict_single
    shap_contributions : dict of feature name -> shap value
    counterfactual_result : dict from generate_counterfactual_recourse

    Returns
    -------
    dict
        Structured executive report containing:
        - executive_headline
        - risk_level_description
        - key_strengths (bulleted list)
        - key_risk_drivers (bulleted list)
        - underwriting_recommendation
        - plain_english_summary (full narrative text)
    """
    prob = prediction_result.get("probability", 0.05)
    prob_pct = prob * 100
    risk_cat = prediction_result.get("risk_category", "Low Risk").upper()

    # 1. Executive Headline (delinquency risk estimate — NOT loan approval/rejection)
    if "LOW" in risk_cat:
        headline = f"Low Estimated Delinquency Risk — {prob_pct:.1f}% Predicted Probability"
        tone_verdict = "Based on the provided inputs, the model estimates a low probability of serious delinquency within the 2-year observation window."
        recommendation = "Decision Support: Low estimated delinquency risk under current thresholds. This is a statistical risk estimate, not a loan approval decision."
    elif "MEDIUM" in risk_cat or "MODERATE" in risk_cat:
        headline = f"Moderate Estimated Delinquency Risk — {prob_pct:.1f}% Predicted Probability"
        tone_verdict = "Based on the provided inputs, the model estimates a moderate probability of serious delinquency within the 2-year observation window."
        recommendation = "Decision Support: Moderate estimated delinquency risk; manual review of income, debt obligations, and credit history is recommended. This is not a lending decision."
    else:
        headline = f"High Estimated Delinquency Risk — {prob_pct:.1f}% Predicted Probability"
        tone_verdict = "Based on the provided inputs, the model estimates an elevated probability of serious delinquency within the 2-year observation window."
        recommendation = "Decision Support: High estimated delinquency risk; enhanced human underwriter review is recommended. This is not an automated loan rejection."

    # 3. Analyze SHAP Strengths and Drivers
    strengths = []
    risk_drivers = []

    if shap_contributions:
        sorted_shap = sorted(shap_contributions.items(), key=lambda x: x[1])
        # Negative SHAP = Decreases default risk (Strengths)
        negative_factors = [item for item in sorted_shap if item[1] < -0.01][:3]
        # Positive SHAP = Increases default risk (Risk Drivers)
        positive_factors = [item for item in sorted_shap if item[1] > 0.01][-3:]
        positive_factors.reverse()

        for feat, val in negative_factors:
            human_name = FEATURE_HUMAN_NAMES.get(feat, feat)
            raw_val = applicant_data.get(feat, "N/A")
            if isinstance(raw_val, float):
                raw_str = f"{raw_val:.2f}"
            else:
                raw_str = str(raw_val)
            strengths.append(f"<b>{human_name}</b> (Recorded: {raw_str}): Exerts a strong downward stabilizing effect on risk ({val:+.3f} SHAP impact).")

        for feat, val in positive_factors:
            human_name = FEATURE_HUMAN_NAMES.get(feat, feat)
            raw_val = applicant_data.get(feat, "N/A")
            if isinstance(raw_val, float):
                raw_str = f"{raw_val:.2f}"
            else:
                raw_str = str(raw_val)
            risk_drivers.append(f"<b>{human_name}</b> (Recorded: {raw_str}): Exerts an upward pressure elevating risk ({val:+.3f} SHAP impact).")

    # Fallbacks if SHAP is empty
    if not strengths:
        income = applicant_data.get("MonthlyIncome", 0)
        if income and income > 5000:
            strengths.append(f"Monthly cash flow capacity of ${income:,.0f} provides debt service cushion.")
        late_30 = applicant_data.get("NumberOfTime30-59DaysPastDueNotWorse", 0)
        if late_30 == 0:
            strengths.append("Zero short-term delinquency incidents in recent billing cycles.")

    if not risk_drivers:
        util = applicant_data.get("RevolvingUtilizationOfUnsecuredLines", 0)
        if util > 0.60:
            risk_drivers.append(f"Revolving credit line utilization of {util*100:.1f}% indicates reliance on credit facilities.")
        debt = applicant_data.get("DebtRatio", 0)
        if debt > 0.50:
            risk_drivers.append(f"Debt-to-income ratio of {debt:.2f} reduces monthly discretionary margin.")

    # 4. Synthesize Full Paragraph (distinguishing model association from causation)
    full_text = (
        f"{tone_verdict} "
        f"Features associated with lower predicted risk for this profile include: "
        f"{', '.join([s.replace('<b>', '').replace('</b>', '') for s in strengths]) if strengths else 'baseline financial attributes'}. "
        f"{'Features associated with higher predicted risk include: ' + ', '.join([r.replace('<b>', '').replace('</b>', '') for r in risk_drivers]) if risk_drivers else 'No major upward risk drivers were identified.'} "
        f"Note: SHAP contributions reflect statistical associations learned by the model, not real-world causation."
    )

    return {
        "executive_headline": headline,
        "tone_verdict": tone_verdict,
        "key_strengths": strengths,
        "key_risk_drivers": risk_drivers,
        "underwriting_recommendation": recommendation,
        "plain_english_summary": full_text
    }
