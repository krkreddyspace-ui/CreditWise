/**
 * Shared TypeScript contracts anchored to FastAPI's generated OpenAPI schema
 * (`./api-types.d.ts`) so field names, aliases (for example
 * "NumberOfTime30-59DaysPastDueNotWorse"), and error models never diverge.
 */
import type { components, operations, paths } from "./api-types";

export type { components, operations, paths };

export type ApplicantProfile = components["schemas"]["ApplicantProfile"];
export type SinglePredictionResponse = components["schemas"]["SinglePredictionResponse"];
export type BatchPredictionRequest = components["schemas"]["BatchPredictionRequest"];
export type BatchPredictionResponse = components["schemas"]["BatchPredictionResponse"];
export type FeatureImpact = components["schemas"]["FeatureImpact"];
export type ExplanationResponse = components["schemas"]["ExplanationResponse"];
export type ConformalResponse = components["schemas"]["ConformalResponse"];
export type RecourseResponse = components["schemas"]["RecourseResponse"];
export type NarrativeResponse = components["schemas"]["NarrativeResponse"];

export type HealthResponse = components["schemas"]["HealthResponse"];
export type VersionResponse = components["schemas"]["VersionResponse"];
export type ResultsSummaryResponse = components["schemas"]["ResultsSummaryResponse"];
export type DecisionThresholdsResponse = components["schemas"]["DecisionThresholdsResponse"];
export type DriftReportResponse = components["schemas"]["DriftReportResponse"];
export type DriftSignalItem = components["schemas"]["DriftSignalItem"];
export type FairnessSummaryResponse = components["schemas"]["FairnessSummaryResponse"];
export type ScorecardSummaryResponse = components["schemas"]["ScorecardSummaryResponse"];
export type ScoreBandInfo = components["schemas"]["ScoreBandInfo"];
export type ExampleApplicantPreset = components["schemas"]["ExampleApplicantPreset"];
export type ExamplesResponse = components["schemas"]["ExamplesResponse"];

export type FieldErrorDetail = components["schemas"]["FieldErrorDetail"];
export type ValidationErrorResponse = components["schemas"]["ValidationErrorResponse"];
export type RateLimitErrorResponse = components["schemas"]["RateLimitErrorResponse"];
export type ApiErrorResponse = components["schemas"]["ApiErrorResponse"];

export interface ModelInfoResponse {
  best_model_name: string;
  feature_count: number;
  feature_names: string[];
  risk_thresholds: {
    low_max: number;
    medium_max: number;
  };
  dataset_size: number | null;
  train_set_size: number | null;
  cal_set_size: number | null;
  test_set_size: number | null;
  random_seed: number | null;
}
