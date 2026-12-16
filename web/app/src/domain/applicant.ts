import {
  APPLICANT_CONSTRAINTS,
  APPLICANT_FIELD_ORDER,
  type OpenApiFieldConstraint,
} from "@shared/openapi-constraints";
import type {
  ApplicantProfile,
  DecisionThresholdsResponse,
  FieldErrorDetail,
} from "@shared/types";

export type ApplicantFieldKey = keyof ApplicantProfile;

export interface FieldUiMeta {
  readonly key: ApplicantFieldKey;
  readonly label: string;
  readonly unit: string;
  readonly helper: string;
  readonly group: "exposure" | "delinquency" | "demographics";
  readonly sliderMin: number;
  readonly sliderMax: number;
  readonly sliderStep: number;
  readonly immutableInRecourse?: boolean;
}

export const FIELD_UI_META: Record<ApplicantFieldKey, FieldUiMeta> = {
  RevolvingUtilizationOfUnsecuredLines: {
    key: "RevolvingUtilizationOfUnsecuredLines",
    label: "Revolving utilization",
    unit: "ratio",
    helper: "Balance divided by unsecured credit limit (e.g. 0.32 = 32%).",
    group: "exposure",
    sliderMin: 0,
    sliderMax: 2.0,
    sliderStep: 0.01,
  },
  DebtRatio: {
    key: "DebtRatio",
    label: "Monthly debt-to-income",
    unit: "ratio",
    helper: "Monthly debt and living obligations relative to gross monthly income.",
    group: "exposure",
    sliderMin: 0,
    sliderMax: 3.0,
    sliderStep: 0.01,
  },
  MonthlyIncome: {
    key: "MonthlyIncome",
    label: "Gross monthly income",
    unit: "$/mo",
    helper: "Optional. Leave blank to use the API default ($5,500/mo).",
    group: "exposure",
    sliderMin: 0,
    sliderMax: 25000,
    sliderStep: 100,
  },
  "NumberOfTime30-59DaysPastDueNotWorse": {
    key: "NumberOfTime30-59DaysPastDueNotWorse",
    label: "30–59 days past due",
    unit: "events",
    helper: "Recorded episodes of payments 30–59 days overdue (last 2 years).",
    group: "delinquency",
    sliderMin: 0,
    sliderMax: 10,
    sliderStep: 1,
  },
  "NumberOfTime60-89DaysPastDueNotWorse": {
    key: "NumberOfTime60-89DaysPastDueNotWorse",
    label: "60–89 days past due",
    unit: "events",
    helper: "Recorded episodes of payments 60–89 days overdue (last 2 years).",
    group: "delinquency",
    sliderMin: 0,
    sliderMax: 10,
    sliderStep: 1,
  },
  NumberOfTimes90DaysLate: {
    key: "NumberOfTimes90DaysLate",
    label: "90+ days late",
    unit: "events",
    helper: "Recorded episodes of payments 90+ days overdue.",
    group: "delinquency",
    sliderMin: 0,
    sliderMax: 10,
    sliderStep: 1,
  },
  NumberOfOpenCreditLinesAndLoans: {
    key: "NumberOfOpenCreditLinesAndLoans",
    label: "Open credit lines & loans",
    unit: "accounts",
    helper: "Active revolving lines, cards, auto, and installment loans.",
    group: "demographics",
    sliderMin: 0,
    sliderMax: 30,
    sliderStep: 1,
  },
  NumberRealEstateLoansOrLines: {
    key: "NumberRealEstateLoansOrLines",
    label: "Real estate loans & HELOCs",
    unit: "accounts",
    helper: "Active mortgages and home-equity credit lines.",
    group: "demographics",
    sliderMin: 0,
    sliderMax: 10,
    sliderStep: 1,
  },
  age: {
    key: "age",
    label: "Applicant age",
    unit: "years",
    helper: "Immutable in counterfactual recourse calculations.",
    group: "demographics",
    sliderMin: 18,
    sliderMax: 95,
    sliderStep: 1,
    immutableInRecourse: true,
  },
  NumberOfDependents: {
    key: "NumberOfDependents",
    label: "Household dependents",
    unit: "people",
    helper: "Optional (defaults to 1 when blank). Immutable in recourse.",
    group: "demographics",
    sliderMin: 0,
    sliderMax: 10,
    sliderStep: 1,
    immutableInRecourse: true,
  },
};

export type ApplicantDraft = Record<ApplicantFieldKey, string>;

export const DEFAULT_PROFILE: ApplicantProfile = {
  RevolvingUtilizationOfUnsecuredLines: 0.24,
  age: 42,
  "NumberOfTime30-59DaysPastDueNotWorse": 0,
  DebtRatio: 0.29,
  MonthlyIncome: 6200,
  NumberOfOpenCreditLinesAndLoans: 7,
  NumberOfTimes90DaysLate: 0,
  NumberRealEstateLoansOrLines: 1,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  NumberOfDependents: 1,
};

export function profileToDraft(profile: ApplicantProfile): ApplicantDraft {
  const draft = {} as ApplicantDraft;
  for (const key of APPLICANT_FIELD_ORDER) {
    const val = profile[key];
    draft[key] = val === null || val === undefined ? "" : String(val);
  }
  return draft;
}

export function getConstraint(key: ApplicantFieldKey): OpenApiFieldConstraint {
  return APPLICANT_CONSTRAINTS[key];
}

export function formatConstraintHint(key: ApplicantFieldKey): string {
  const c = getConstraint(key);
  const parts: string[] = [];
  if (c.min !== null && c.max !== null) {
    parts.push(`Range ${c.min}–${c.max}`);
  } else if (c.min !== null) {
    parts.push(`Min ${c.min}`);
  }
  if (c.type === "integer") {
    parts.push("whole number");
  }
  if (!c.required || c.nullable) {
    parts.push(c.default !== null ? `optional (default ${c.default})` : "optional");
  } else {
    parts.push("required");
  }
  return parts.join(" · ");
}

export function validateDraftField(key: ApplicantFieldKey, raw: string): string | null {
  const c = getConstraint(key);
  const trimmed = raw.trim();

  if (trimmed === "") {
    if (c.required && c.default === null) {
      return `${FIELD_UI_META[key].label} is required.`;
    }
    return null;
  }

  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return "Enter a valid number.";
  }
  if (c.type === "integer" && !Number.isInteger(num)) {
    return "Must be a whole integer.";
  }
  if (c.min !== null && num < c.min) {
    return `Must be at least ${c.min}.`;
  }
  if (c.max !== null && num > c.max) {
    return `Must be at most ${c.max}.`;
  }
  return null;
}

export function validateAndBuildProfile(draft: ApplicantDraft): {
  profile: ApplicantProfile | null;
  errors: Partial<Record<ApplicantFieldKey, string>>;
} {
  const errors: Partial<Record<ApplicantFieldKey, string>> = {};
  const out = {} as ApplicantProfile;

  for (const key of APPLICANT_FIELD_ORDER) {
    const raw = draft[key] ?? "";
    const msg = validateDraftField(key, raw);
    if (msg) {
      errors[key] = msg;
      continue;
    }
    const c = getConstraint(key);
    const trimmed = raw.trim();
    if (trimmed === "") {
      // Optional nullable fields transmit server default clearly (or null when nullable)
      if (key === "MonthlyIncome") {
        out.MonthlyIncome = c.default ?? 5500;
      } else if (key === "NumberOfDependents") {
        out.NumberOfDependents = c.default ?? 1;
      } else {
        (out as Record<string, number | null>)[key] = c.default ?? 0;
      }
    } else {
      const parsed = Number(trimmed);
      (out as Record<string, number | null>)[key] =
        c.type === "integer" ? Math.trunc(parsed) : parsed;
    }
  }

  return {
    profile: Object.keys(errors).length === 0 ? out : null,
    errors,
  };
}

export function mapApiFieldErrors(
  fieldErrors: readonly FieldErrorDetail[],
): Partial<Record<ApplicantFieldKey, string>> {
  const mapped: Partial<Record<ApplicantFieldKey, string>> = {};
  const validKeys = new Set<string>(APPLICANT_FIELD_ORDER);

  for (const item of fieldErrors) {
    const candidates = [
      item.field,
      ...(Array.isArray(item.loc) ? item.loc.map(String) : []),
    ];
    for (const cand of candidates) {
      const normalized =
        cand === "NumberOfTime30_59DaysPastDueNotWorse"
          ? "NumberOfTime30-59DaysPastDueNotWorse"
          : cand === "NumberOfTime60_89DaysPastDueNotWorse"
            ? "NumberOfTime60-89DaysPastDueNotWorse"
            : cand;
      if (validKeys.has(normalized)) {
        mapped[normalized as ApplicantFieldKey] = item.message;
        break;
      }
    }
  }
  return mapped;
}

export interface DecisionClassification {
  category: "low" | "medium" | "high";
  label: string;
  decisionSupport: string;
  lowMax: number;
  mediumMax: number;
}

export function classifyProbabilityBand(
  probability: number,
  thresholds?: DecisionThresholdsResponse | null,
): DecisionClassification {
  const lowMax = thresholds?.active_risk_thresholds?.low_max ?? 0.3;
  const mediumMax = thresholds?.active_risk_thresholds?.medium_max ?? 0.6;
  const bands = thresholds?.bands ?? [];

  if (probability < lowMax) {
    const match = bands.find((b) => b.category === "low");
    return {
      category: "low",
      label: match?.label ?? "Low Risk",
      decisionSupport: match?.decision_support ?? "Favorable",
      lowMax,
      mediumMax,
    };
  }
  if (probability < mediumMax) {
    const match = bands.find((b) => b.category === "medium");
    return {
      category: "medium",
      label: match?.label ?? "Medium Risk",
      decisionSupport: match?.decision_support ?? "Review Recommended",
      lowMax,
      mediumMax,
    };
  }
  const match = bands.find((b) => b.category === "high");
  return {
    category: "high",
    label: match?.label ?? "High Risk",
    decisionSupport: match?.decision_support ?? "High Risk — Further Review Required",
    lowMax,
    mediumMax,
  };
}

export interface RulerGeometry {
  lowPct: number;
  reviewPct: number;
  highPct: number;
  pointPct: number;
  lowerPct: number | null;
  upperPct: number | null;
  intervalSpansBoundary: boolean;
  classification: DecisionClassification;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

export function computeRulerGeometry(
  probability: number,
  thresholds?: DecisionThresholdsResponse | null,
  interval?: { lowerBound: number; upperBound: number } | null,
): RulerGeometry {
  const classification = classifyProbabilityBand(probability, thresholds);
  const low = clamp01(classification.lowMax);
  const med = Math.max(low, clamp01(classification.mediumMax));
  const pt = clamp01(probability);

  const lower = interval ? clamp01(interval.lowerBound) : null;
  const upper = interval ? Math.max(lower ?? 0, clamp01(interval.upperBound)) : null;

  let intervalSpansBoundary = false;
  if (lower !== null && upper !== null) {
    const spansLow = lower < low && upper >= low;
    const spansMed = lower < med && upper >= med;
    intervalSpansBoundary = spansLow || spansMed;
  }

  return {
    lowPct: Number((low * 100).toFixed(2)),
    reviewPct: Number(((med - low) * 100).toFixed(2)),
    highPct: Number(((1 - med) * 100).toFixed(2)),
    pointPct: Number((pt * 100).toFixed(2)),
    lowerPct: lower === null ? null : Number((lower * 100).toFixed(2)),
    upperPct: upper === null ? null : Number((upper * 100).toFixed(2)),
    intervalSpansBoundary,
    classification,
  };
}
