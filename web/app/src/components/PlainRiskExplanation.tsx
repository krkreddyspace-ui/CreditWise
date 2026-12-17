import type { ApplicantProfile, FeatureImpact, SinglePredictionResponse } from "@shared/types";
import { formatPercent, formatUsd } from "../domain/format";

const relatedDetails: Record<string, string> = {
  log_revolving_utilization: "RevolvingUtilizationOfUnsecuredLines",
  log_debt_ratio: "DebtRatio",
  log_monthly_income: "MonthlyIncome",
  has_past_due: "total_past_due",
};

function describeDetails(profile: ApplicantProfile): Record<string, { label: string; value?: string }> {
  const late30 = profile["NumberOfTime30-59DaysPastDueNotWorse"] ?? 0;
  const late60 = profile["NumberOfTime60-89DaysPastDueNotWorse"] ?? 0;
  const late90 = profile.NumberOfTimes90DaysLate ?? 0;
  const count = (value: number | null | undefined) => value?.toLocaleString("en-US");

  return {
    RevolvingUtilizationOfUnsecuredLines: { label: "Share of available credit already used", value: formatPercent(profile.RevolvingUtilizationOfUnsecuredLines, 1) },
    DebtRatio: { label: "Share of monthly income going to debt and bills", value: formatPercent(profile.DebtRatio, 1) },
    MonthlyIncome: { label: "Monthly income before taxes", value: profile.MonthlyIncome == null ? undefined : formatUsd(profile.MonthlyIncome, 0) },
    age: { label: "Applicant’s age", value: `${profile.age} years` },
    "NumberOfTime30-59DaysPastDueNotWorse": { label: "Payments 30 to 59 days late", value: count(late30) },
    "NumberOfTime60-89DaysPastDueNotWorse": { label: "Payments 60 to 89 days late", value: count(late60) },
    NumberOfTimes90DaysLate: { label: "Payments 90 or more days late", value: count(late90) },
    total_past_due: { label: "Total recorded late payments", value: count(late30 + late60 + late90) },
    NumberOfOpenCreditLinesAndLoans: { label: "Open loans and credit accounts", value: count(profile.NumberOfOpenCreditLinesAndLoans) },
    NumberRealEstateLoansOrLines: { label: "Home loans and credit secured by property", value: count(profile.NumberRealEstateLoansOrLines) },
    NumberOfDependents: { label: "People the applicant financially supports", value: count(profile.NumberOfDependents) },
    income_per_dependent: { label: "Monthly income compared with the number of people it supports" },
    credit_line_density: { label: "Number of open loans and credit accounts compared with the applicant’s age" },
  };
}

function describeChance(percent: number) {
  if (percent > 0 && percent < 1) return "fewer than 1 out of 100";
  if (percent > 99 && percent < 100) return "more than 99 out of 100";
  return `about ${Math.round(percent)} out of 100`;
}

interface PlainRiskExplanationProps {
  prediction: SinglePredictionResponse;
  profile: ApplicantProfile;
  factors?: FeatureImpact[];
  factorsUnavailable: boolean;
}

export function PlainRiskExplanation({ prediction, profile, factors, factorsUnavailable }: PlainRiskExplanationProps) {
  const details = describeDetails(profile);
  const effects = new Map<string, number>();
  for (const factor of factors ?? []) {
    const key = relatedDetails[factor.feature] ?? factor.feature;
    if (Object.hasOwn(details, key) && Number.isFinite(factor.shap_value)) {
      effects.set(key, (effects.get(key) ?? 0) + factor.shap_value);
    }
  }
  const ranked = [...effects].sort((left, right) => Math.abs(right[1]) - Math.abs(left[1]));
  const groups = [
    { title: "What raised the estimate", entries: ranked.filter(([, effect]) => effect > 0).slice(0, 3) },
    { title: "What lowered the estimate", entries: ranked.filter(([, effect]) => effect < 0).slice(0, 3) },
  ];

  return (
    <section className="plain-risk" aria-labelledby="plain-risk-heading">
      <h3 id="plain-risk-heading">Your result in plain language</h3>
      <p>
        Based on past records, CreditWise estimates that {describeChance(prediction.probability * 100)} people
        with similar details could fall 90 days or more behind on a payment within the next two years.
        CreditWise puts this estimate in its <strong>{prediction.risk_category.toLowerCase()}</strong> group.
      </p>
      {groups.some(({ entries }) => entries.length > 0) ? (
        <div className="plain-risk__factors">
          {groups.filter(({ entries }) => entries.length > 0).map(({ title, entries }) => (
            <div key={title}>
              <h4>{title}</h4>
              <ul>
                {entries.map(([key]) => (
                  <li key={key}>
                    {details[key].label}{details[key].value ? <> (<strong>{details[key].value}</strong>)</> : null}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      ) : (
        <p>{factorsUnavailable ? "The details behind this estimate are unavailable right now."
          : factors ? "There are no individual details to highlight for this result."
            : "Checking which details mattered most…"}</p>
      )}
      <p className="plain-risk__note">
        This is an estimate. A lender would still need to review the applicant’s circumstances before deciding on a loan.
      </p>
    </section>
  );
}
