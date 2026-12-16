// Auto-generated from FastAPI OpenAPI ApplicantProfile schema and src/config.py.
// Re-run: python web/shared/generate_constraints.py

export interface OpenApiFieldConstraint {
  readonly type: "integer" | "number";
  readonly required: boolean;
  readonly nullable: boolean;
  readonly default: number | null;
  readonly min: number | null;
  readonly max: number | null;
}

export const APPLICANT_FIELD_ORDER = [
  "RevolvingUtilizationOfUnsecuredLines",
  "age",
  "NumberOfTime30-59DaysPastDueNotWorse",
  "DebtRatio",
  "MonthlyIncome",
  "NumberOfOpenCreditLinesAndLoans",
  "NumberOfTimes90DaysLate",
  "NumberRealEstateLoansOrLines",
  "NumberOfTime60-89DaysPastDueNotWorse",
  "NumberOfDependents"
] as const;

export const APPLICANT_CONSTRAINTS = {
  "RevolvingUtilizationOfUnsecuredLines": {
    "type": "number",
    "required": true,
    "nullable": false,
    "default": null,
    "min": 0.0,
    "max": 100.0
  },
  "age": {
    "type": "integer",
    "required": true,
    "nullable": false,
    "default": null,
    "min": 18.0,
    "max": 110.0
  },
  "NumberOfTime30-59DaysPastDueNotWorse": {
    "type": "integer",
    "required": false,
    "nullable": false,
    "default": 0,
    "min": 0.0,
    "max": 50.0
  },
  "DebtRatio": {
    "type": "number",
    "required": true,
    "nullable": false,
    "default": null,
    "min": 0.0,
    "max": 100.0
  },
  "MonthlyIncome": {
    "type": "number",
    "required": false,
    "nullable": true,
    "default": 5500.0,
    "min": 0.0,
    "max": null
  },
  "NumberOfOpenCreditLinesAndLoans": {
    "type": "integer",
    "required": true,
    "nullable": false,
    "default": null,
    "min": 0.0,
    "max": 100.0
  },
  "NumberOfTimes90DaysLate": {
    "type": "integer",
    "required": false,
    "nullable": false,
    "default": 0,
    "min": 0.0,
    "max": 50.0
  },
  "NumberRealEstateLoansOrLines": {
    "type": "integer",
    "required": true,
    "nullable": false,
    "default": null,
    "min": 0.0,
    "max": 50.0
  },
  "NumberOfTime60-89DaysPastDueNotWorse": {
    "type": "integer",
    "required": false,
    "nullable": false,
    "default": 0,
    "min": 0.0,
    "max": 50.0
  },
  "NumberOfDependents": {
    "type": "integer",
    "required": false,
    "nullable": true,
    "default": 1,
    "min": 0.0,
    "max": 20.0
  }
} as const;

export const MAX_BATCH_SIZE = 1000 as const;
export const PSI_WARN_THRESHOLD = 0.1 as const;
export const PSI_ALERT_THRESHOLD = 0.25 as const;
export const API_APP_DISCLAIMER = "CreditWise is an academic decision-support prototype. Predictions are estimates based on historical data and should NOT be treated as financial advice or an automated lending decision. SHAP values explain the model's prediction, not real-world causation." as const;
