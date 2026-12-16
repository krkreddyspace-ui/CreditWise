import type {
  ApplicantProfile,
  BatchPredictionResponse,
  ConformalResponse,
  DecisionThresholdsResponse,
  DriftReportResponse,
  ExamplesResponse,
  ExplanationResponse,
  FairnessSummaryResponse,
  FieldErrorDetail,
  HealthResponse,
  ModelInfoResponse,
  NarrativeResponse,
  RateLimitErrorResponse,
  RecourseResponse,
  ResultsSummaryResponse,
  ScorecardSummaryResponse,
  SinglePredictionResponse,
  ValidationErrorResponse,
  VersionResponse,
} from "@shared/types";

export interface ModelPerformanceResponse {
  is_demo_model: boolean;
  model_version: string;
  best_model_name: string | null;
  models: Array<Record<string, unknown>>;
  calibration: Record<string, unknown>;
  conformal: Record<string, unknown>;
}

export type ApiErrorKind =
  | "validation"
  | "rate_limit"
  | "server"
  | "http"
  | "network"
  | "aborted";

export class ApiClientError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;
  readonly retryAfterSeconds?: number;
  readonly fieldErrors: readonly FieldErrorDetail[];

  constructor(params: {
    kind: ApiErrorKind;
    message: string;
    status?: number;
    retryAfterSeconds?: number;
    fieldErrors?: readonly FieldErrorDetail[];
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.kind = params.kind;
    this.status = params.status;
    this.retryAfterSeconds = params.retryAfterSeconds;
    this.fieldErrors = params.fieldErrors ?? [];
  }
}

export function isAbortError(err: unknown): boolean {
  return (
    (err instanceof ApiClientError && err.kind === "aborted") ||
    (err instanceof DOMException && err.name === "AbortError")
  );
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}

function combineSignals(external?: AbortSignal, timeoutMs = 15000): {
  signal: AbortSignal;
  cleanup: () => void;
  wasTimeout: () => boolean;
} {
  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (external) {
    if (external.aborted) {
      controller.abort();
    } else {
      external.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    wasTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      external?.removeEventListener("abort", onExternalAbort);
    },
  };
}

async function parseErrorResponse(res: Response): Promise<ApiClientError> {
  const status = res.status;
  let payload: unknown = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }

  if (status === 422 && payload && typeof payload === "object") {
    const v = payload as Partial<ValidationErrorResponse>;
    return new ApiClientError({
      kind: "validation",
      status,
      message: v.detail || "One or more input fields failed validation.",
      fieldErrors: Array.isArray(v.field_errors) ? v.field_errors : [],
    });
  }

  if (status === 429) {
    const headerRetry = Number(res.headers.get("Retry-After") || "0");
    const r = (payload && typeof payload === "object"
      ? payload
      : {}) as Partial<RateLimitErrorResponse>;
    const retryAfter = Math.max(
      1,
      Number.isFinite(r.retry_after_seconds)
        ? Number(r.retry_after_seconds)
        : Number.isFinite(headerRetry) && headerRetry > 0
          ? headerRetry
          : 60,
    );
    return new ApiClientError({
      kind: "rate_limit",
      status,
      retryAfterSeconds: retryAfter,
      message: `Rate limit reached. Retry available in ${retryAfter}s.`,
    });
  }

  if (status >= 500) {
    return new ApiClientError({
      kind: "server",
      status,
      message: "The API encountered an internal error while processing this request.",
    });
  }

  const detail =
    payload && typeof payload === "object" && "detail" in payload && typeof payload.detail === "string"
      ? payload.detail
      : `Request failed with status ${status}.`;

  return new ApiClientError({
    kind: "http",
    status,
    message: detail,
  });
}

async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, signal: externalSignal, timeoutMs = 15000 } = options;
  const { signal, cleanup, wasTimeout } = combineSignals(externalSignal, timeoutMs);

  try {
    const res = await fetch(path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
    if (!res.ok) {
      throw await parseErrorResponse(res);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      if (wasTimeout()) {
        throw new ApiClientError({
          kind: "network",
          message: "Request timed out while waiting for the FastAPI server.",
        });
      }
      throw new ApiClientError({
        kind: "aborted",
        message: "Request cancelled.",
      });
    }
    throw new ApiClientError({
      kind: "network",
      message: "Unable to reach the FastAPI server. Check that uvicorn is running.",
    });
  } finally {
    cleanup();
  }
}

export async function requestPdfBlob(
  path: string,
  body: ApplicantProfile,
  signal?: AbortSignal,
): Promise<Blob> {
  const { signal: combined, cleanup, wasTimeout } = combineSignals(signal, 30000);
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: combined,
    });
    if (!res.ok) {
      throw await parseErrorResponse(res);
    }
    return await res.blob();
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError({
        kind: wasTimeout() ? "network" : "aborted",
        message: wasTimeout() ? "PDF generation timed out." : "PDF generation cancelled.",
      });
    }
    throw new ApiClientError({
      kind: "network",
      message: "Unable to reach the FastAPI server for PDF generation.",
    });
  } finally {
    cleanup();
  }
}

export const api = {
  getHealth: (signal?: AbortSignal) => requestJson<HealthResponse>("/health", { signal }),
  getVersion: (signal?: AbortSignal) => requestJson<VersionResponse>("/version", { signal }),
  getExamples: (signal?: AbortSignal) => requestJson<ExamplesResponse>("/examples", { signal }),
  getThresholds: (signal?: AbortSignal) =>
    requestJson<DecisionThresholdsResponse>("/decision/thresholds", { signal }),
  getModelInfo: (signal?: AbortSignal) => requestJson<ModelInfoResponse>("/model/info", { signal }),
  getModelPerformance: (signal?: AbortSignal) =>
    requestJson<ModelPerformanceResponse>("/model/performance", { signal }),
  getResultsSummary: (signal?: AbortSignal) =>
    requestJson<ResultsSummaryResponse>("/results/summary", { signal }),
  getFairnessSummary: (signal?: AbortSignal) =>
    requestJson<FairnessSummaryResponse>("/fairness/summary", { signal }),
  getScorecardSummary: (signal?: AbortSignal) =>
    requestJson<ScorecardSummaryResponse>("/scorecard/summary", { signal }),
  getMonitoringDrift: (signal?: AbortSignal) =>
    requestJson<DriftReportResponse>("/monitoring/drift", { signal }),
  predict: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<SinglePredictionResponse>("/predict", { method: "POST", body: profile, signal }),
  simulate: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<SinglePredictionResponse>("/predict?simulation=true", { method: "POST", body: profile, signal }),
  predictBatch: (applicants: ApplicantProfile[], simulation = false, signal?: AbortSignal) =>
    requestJson<BatchPredictionResponse>(simulation ? "/predict/batch?simulation=true" : "/predict/batch", {
      method: "POST",
      body: { applicants },
      signal,
      timeoutMs: 30000,
    }),
  explain: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<ExplanationResponse>("/explain", {
      method: "POST",
      body: profile,
      signal,
      timeoutMs: 25000,
    }),
  conformal: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<ConformalResponse>("/conformal", { method: "POST", body: profile, signal }),
  recourse: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<RecourseResponse>("/recourse", {
      method: "POST",
      body: profile,
      signal,
      timeoutMs: 25000,
    }),
  narrative: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestJson<NarrativeResponse>("/narrative", {
      method: "POST",
      body: profile,
      signal,
      timeoutMs: 25000,
    }),
  downloadDossierPdf: (profile: ApplicantProfile, signal?: AbortSignal) =>
    requestPdfBlob("/dossier/pdf", profile, signal),
};
