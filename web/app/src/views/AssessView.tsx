import { useCallback, useEffect, useRef, useState } from "react";
import { API_APP_DISCLAIMER, APPLICANT_FIELD_ORDER } from "@shared/openapi-constraints";
import type {
  ApplicantProfile,
  ConformalResponse,
  DecisionThresholdsResponse,
  ExampleApplicantPreset,
  ExplanationResponse,
  NarrativeResponse,
  RecourseResponse,
  SinglePredictionResponse,
} from "@shared/types";
import { api, ApiClientError, isAbortError } from "../api/client";
import { DecisionRuler } from "../components/DecisionRuler";
import { ErrorBanner } from "../components/ErrorBanner";
import { PlainRiskExplanation } from "../components/PlainRiskExplanation";
import { DownloadIcon } from "../components/Icons";
import { ShapDriversChart } from "../components/ShapDriversChart";
import { SkeletonBlock } from "../components/Skeletons";
import {
  DEFAULT_PROFILE,
  FIELD_UI_META,
  formatConstraintHint,
  mapApiFieldErrors,
  validateAndBuildProfile,
  validateDraftField,
  type ApplicantDraft,
  type ApplicantFieldKey,
} from "../domain/applicant";
import { formatPctPoints, safeCell } from "../domain/format";
import { useRateLimitCountdown } from "../hooks/useRateLimitCountdown";

interface AsyncPart<T> {
  status: "idle" | "loading" | "success" | "error";
  data: T | null;
  error: ApiClientError | null;
}

function renderFormattedDriver(raw: string) {
  const parts = raw.split(/(<b>.*?<\/b>)/gi);
  return parts.map((part, idx) => {
    const match = /^<b>(.*)<\/b>$/i.exec(part);
    if (match) {
      return <strong key={idx}>{match[1]}</strong>;
    }
    return <span key={idx}>{part}</span>;
  });
}

function initPart<T>(): AsyncPart<T> {
  return { status: "idle", data: null, error: null };
}

interface AssessViewProps {
  batchProfile?: ApplicantProfile;
  draft: ApplicantDraft;
  onDraftChange: (next: ApplicantDraft) => void;
  onLoadProfile: (profile: ApplicantProfile) => ApplicantDraft;
}

export function AssessView({
  batchProfile,
  draft,
  onDraftChange,
  onLoadProfile,
}: AssessViewProps) {
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<ApplicantFieldKey, string>>>({});
  const [presets, setPresets] = useState<ExampleApplicantPreset[]>([]);
  const [presetsLoading, setPresetsLoading] = useState(true);
  const [presetsNote, setPresetsNote] = useState<string>("");
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [appliedDefaults, setAppliedDefaults] = useState<string[]>([]);
  const [thresholds, setThresholds] = useState<DecisionThresholdsResponse | null>(null);

  const [predictPart, setPredictPart] = useState<AsyncPart<SinglePredictionResponse>>(initPart);
  const [conformalPart, setConformalPart] = useState<AsyncPart<ConformalResponse>>(initPart);
  const [explainPart, setExplainPart] = useState<AsyncPart<ExplanationResponse>>(initPart);
  const [narrativePart, setNarrativePart] = useState<AsyncPart<NarrativeResponse>>(initPart);
  const [recoursePart, setRecoursePart] = useState<AsyncPart<RecourseResponse>>(initPart);
  const [lastAssessedProfile, setLastAssessedProfile] = useState<ApplicantProfile | null>(null);
  const [logStatus, setLogStatus] = useState<AsyncPart<SinglePredictionResponse>["status"]>("idle");
  const [pdfBusy, setPdfBusy] = useState(false);
  const [pdfError, setPdfError] = useState<ApiClientError | null>(null);

  const { remainingSeconds, startCountdown } = useRateLimitCountdown();
  const activeRunRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.allSettled([
      api.getExamples(controller.signal),
      api.getThresholds(controller.signal),
    ]).then(([exRes, thrRes]) => {
      if (controller.signal.aborted) return;
      if (exRes.status === "fulfilled") {
        setPresets(exRes.value.presets);
        setPresetsNote(exRes.value.source_note);
      }
      if (thrRes.status === "fulfilled") {
        setThresholds(thrRes.value);
      }
      setPresetsLoading(false);
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    return () => {
      activeRunRef.current?.abort();
    };
  }, []);

  const runAssessment = useCallback(
    async (profileToRun: ApplicantProfile) => {
      activeRunRef.current?.abort();
      const controller = new AbortController();
      activeRunRef.current = controller;

      setLastAssessedProfile(profileToRun);
      setPdfError(null);
      setPredictPart({ status: "loading", data: null, error: null });
      setConformalPart({ status: "loading", data: null, error: null });
      setExplainPart({ status: "loading", data: null, error: null });
      setNarrativePart({ status: "loading", data: null, error: null });
      setRecoursePart({ status: "loading", data: null, error: null });

      const captureErr = (err: unknown): ApiClientError | null => {
        if (controller.signal.aborted || isAbortError(err)) return null;
        if (err instanceof ApiClientError) {
          if (err.kind === "rate_limit" && err.retryAfterSeconds) {
            startCountdown(err.retryAfterSeconds);
          }
          if (err.kind === "validation" && err.fieldErrors.length > 0) {
            setFieldErrors((prev) => ({
              ...prev,
              ...mapApiFieldErrors(err.fieldErrors),
            }));
          }
          return err;
        }
        return new ApiClientError({
          kind: "network",
          message: "Unexpected communication error.",
        });
      };

      const p1 = api
        .simulate(profileToRun, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) {
            setPredictPart({ status: "success", data, error: null });
          }
        })
        .catch((err) => {
          const parsed = captureErr(err);
          if (parsed && !controller.signal.aborted) {
            setPredictPart({ status: "error", data: null, error: parsed });
          }
        });

      const p2 = api
        .conformal(profileToRun, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) {
            setConformalPart({ status: "success", data, error: null });
          }
        })
        .catch((err) => {
          const parsed = captureErr(err);
          if (parsed && !controller.signal.aborted) {
            setConformalPart({ status: "error", data: null, error: parsed });
          }
        });

      const p3 = api
        .explain(profileToRun, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) {
            setExplainPart({ status: "success", data, error: null });
          }
        })
        .catch((err) => {
          const parsed = captureErr(err);
          if (parsed && !controller.signal.aborted) {
            setExplainPart({ status: "error", data: null, error: parsed });
          }
        });

      const p4 = api
        .narrative(profileToRun, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) {
            setNarrativePart({ status: "success", data, error: null });
          }
        })
        .catch((err) => {
          const parsed = captureErr(err);
          if (parsed && !controller.signal.aborted) {
            setNarrativePart({ status: "error", data: null, error: parsed });
          }
        });

      const p5 = api
        .recourse(profileToRun, controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) {
            setRecoursePart({ status: "success", data, error: null });
          }
        })
        .catch((err) => {
          const parsed = captureErr(err);
          if (parsed && !controller.signal.aborted) {
            setRecoursePart({ status: "error", data: null, error: parsed });
          }
        });

      await Promise.allSettled([p1, p2, p3, p4, p5]);
    },
    [startCountdown],
  );

  const clearAssessment = () => {
    activeRunRef.current?.abort();
    setLastAssessedProfile(null);
    setLogStatus("idle");
    setPredictPart(initPart());
    setConformalPart(initPart());
    setExplainPart(initPart());
    setNarrativePart(initPart());
    setRecoursePart(initPart());
    setAppliedDefaults([]);
    setPdfError(null);
  };

  const handleFieldInput = (key: ApplicantFieldKey, value: string) => {
    clearAssessment();
    setActivePresetId(null);
    const nextDraft = { ...draft, [key]: value };
    onDraftChange(nextDraft);
    const err = validateDraftField(key, value);
    setFieldErrors((prev) => {
      const updated = { ...prev };
      if (err) {
        updated[key] = err;
      } else {
        delete updated[key];
      }
      return updated;
    });
  };

  // Keep edits out of monitoring and coalesce rapid keystrokes into one preview.
  useEffect(() => {
    if (remainingSeconds > 0 || predictPart.status !== "idle") return;
    const { profile, errors } = validateAndBuildProfile(draft);
    if (!profile) {
      setFieldErrors(errors);
      return;
    }
    const timer = window.setTimeout(() => {
      const defaultsUsed: string[] = [];
      if (draft.MonthlyIncome.trim() === "") defaultsUsed.push("MonthlyIncome=5500");
      if (draft.NumberOfDependents.trim() === "") defaultsUsed.push("NumberOfDependents=1");
      setAppliedDefaults(defaultsUsed);
      void runAssessment(profile);
    }, 350);
    return () => window.clearTimeout(timer);
  }, [draft, predictPart.status, remainingSeconds, runAssessment]);

  const logAssessment = async () => {
    const signal = activeRunRef.current?.signal;
    if (!lastAssessedProfile || !signal || signal.aborted) return;
    setLogStatus("loading");
    try {
      const result = await api.predict(lastAssessedProfile, signal);
      if (!signal.aborted) setLogStatus(result.monitoring_saved ? "success" : "error");
    } catch (err) {
      if (signal.aborted) return;
      if (err instanceof ApiClientError && err.retryAfterSeconds) {
        startCountdown(err.retryAfterSeconds);
      }
      setLogStatus("error");
    }
  };

  const handleApplyPreset = (preset: ExampleApplicantPreset) => {
    clearAssessment();
    setActivePresetId(preset.id);
    onLoadProfile(preset.profile);
    setFieldErrors({});
  };

  const handleResetDefaults = () => {
    clearAssessment();
    setActivePresetId(null);
    onLoadProfile(batchProfile ?? DEFAULT_PROFILE);
    setFieldErrors({});
  };

  const handleDownloadPdf = async () => {
    if (!lastAssessedProfile) return;
    setPdfBusy(true);
    setPdfError(null);
    try {
      const signal = activeRunRef.current?.signal;
      const blob = await api.downloadDossierPdf(lastAssessedProfile);
      if (signal?.aborted) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "CreditWise_Audit_Dossier.pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      if (!isAbortError(err)) {
        setPdfError(
          err instanceof ApiClientError
            ? err
            : new ApiClientError({ kind: "network", message: "PDF download failed." }),
        );
      }
    } finally {
      setPdfBusy(false);
    }
  };

  const hasStarted =
    predictPart.status !== "idle" ||
    conformalPart.status !== "idle" ||
    explainPart.status !== "idle" ||
    narrativePart.status !== "idle" ||
    recoursePart.status !== "idle";

  const fieldGroups: Array<{
    id: "exposure" | "delinquency" | "demographics";
    heading: string;
    keys: ApplicantFieldKey[];
  }> = [
    {
      id: "exposure",
      heading: "Credit utilization, debt & income",
      keys: ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"],
    },
    {
      id: "delinquency",
      heading: "Recorded delinquency history",
      keys: [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
      ],
    },
    {
      id: "demographics",
      heading: "Credit accounts & applicant profile",
      keys: [
        "NumberOfOpenCreditLinesAndLoans",
        "NumberRealEstateLoansOrLines",
        "age",
        "NumberOfDependents",
      ],
    },
  ];

  // Ensure every OpenAPI key appears cleanly
  const coveredKeys = new Set(fieldGroups.flatMap((g) => g.keys));
  const extraKeys = APPLICANT_FIELD_ORDER.filter((k) => !coveredKeys.has(k));
  if (extraKeys.length > 0) {
    fieldGroups[2].keys.push(...extraKeys);
  }

  return (
    <div className="screen-stack">
      <div className="screen-head">
        <div>
          <h1>Applicant Risk Assessment</h1>
          <p className="screen-lead">
            {batchProfile
              ? "Explore this applicant’s risk factors. Changes here only affect this preview."
              : "Estimate the chance of serious delinquency within two years and explore the factors behind it."}
          </p>
        </div>
        {lastAssessedProfile && predictPart.status === "success" ? (
          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => void handleDownloadPdf()}
            disabled={pdfBusy}
          >
            <DownloadIcon />
            <span>{pdfBusy ? "Generating PDF…" : "Download dossier PDF"}</span>
          </button>
        ) : null}
      </div>

      {pdfError ? (
        <ErrorBanner
          error={pdfError}
          retryAfterSeconds={remainingSeconds}
          title="Dossier export failed"
          onRetry={() => void handleDownloadPdf()}
        />
      ) : null}

      <div className="assess-layout">
        <section className="panel" aria-labelledby="form-heading">
          <h2 id="form-heading">Applicant inputs</h2>

          {!batchProfile && (
            <div className="preset-block" aria-label="Illustrative input presets">
              <div className="preset-block__head">
                <h3 className="input-heading">
                  <svg viewBox="0 0 24 24" aria-hidden="true">
                    <circle cx="12" cy="7" r="4" />
                    <path d="M4 21v-2a8 6 0 0 1 16 0v2" />
                  </svg>
                  Try a sample profile
                </h3>
                <span className="chip chip--cool">Simulated</span>
              </div>
              {presetsLoading ? (
                <div className="preset-skeleton" aria-busy="true" aria-label="Loading presets">
                  <div className="skeleton-pill" />
                  <div className="skeleton-pill" />
                  <div className="skeleton-pill" />
                </div>
              ) : presets.length > 0 ? (
                <>
                  <div className="preset-buttons">
                    {presets.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        aria-pressed={activePresetId === preset.id}
                        className={`btn btn--secondary btn--sm ${
                          activePresetId === preset.id ? "btn--preset-active" : ""
                        }`}
                        onClick={() => handleApplyPreset(preset)}
                        title={preset.summary}
                      >
                        {preset.title}
                      </button>
                    ))}
                  </div>
                  {presetsNote ? <p className="field-helper">{presetsNote}</p> : null}
                </>
              ) : (
                <p className="field-helper">
                  Example presets unavailable; enter applicant metrics below directly.
                </p>
              )}
            </div>
          )}

          <h3 className="input-heading" id="manual-heading">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M3 7h4m5 0h9M3 17h9m5 0h4" />
              <circle cx="9.5" cy="7" r="2.5" />
              <circle cx="14.5" cy="17" r="2.5" />
            </svg>
            Tune inputs manually
          </h3>
          <form aria-labelledby="manual-heading" onSubmit={(event) => event.preventDefault()} noValidate className="applicant-form">
            {fieldGroups.map((group) => (
              <fieldset key={group.id} className="field-group">
                <legend className="field-group__legend">{group.heading}</legend>
                <div className="field-grid">
                  {group.keys.map((key) => {
                    const meta = FIELD_UI_META[key];
                    const err = fieldErrors[key];
                    const inputId = `field-${key}`;
                    const helperId = `helper-${key}`;
                    const errorId = `error-${key}`;
                    return (
                      <div key={key} className={`form-field ${err ? "form-field--invalid" : ""}`}>
                        <label htmlFor={inputId} className="form-field__label">
                          <span>{meta.label}</span>
                          <span className="form-field__unit">{meta.unit}</span>
                        </label>
                        <input
                          id={inputId}
                          name={key}
                          type="number"
                          step="any"
                          inputMode="decimal"
                          value={draft[key] ?? ""}
                          onChange={(e) => handleFieldInput(key, e.target.value)}
                          aria-invalid={err ? "true" : "false"}
                          aria-describedby={err ? `${helperId} ${errorId}` : helperId}
                          className="text-input"
                        />
                        <div>
                          <p id={helperId} className="field-helper">
                            {meta.helper} <span className="field-bounds">{formatConstraintHint(key)}</span>
                          </p>
                          <p id={errorId} className="field-error" role={err ? "alert" : undefined}>
                            {err ?? ""}
                          </p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </fieldset>
            ))}

            <div className="form-actions">
              {!batchProfile && (
                <>
                  <button
                    type="button"
                    className="btn btn--primary"
                    disabled={predictPart.status !== "success" || remainingSeconds > 0 ||
                      logStatus === "loading" || logStatus === "success"}
                    onClick={() => void logAssessment()}
                  >
                    {logStatus === "loading" ? "Logging…" : logStatus === "success"
                      ? "Logged to monitoring" : "Log to monitoring"}
                  </button>
                  {logStatus === "error" && <span role="alert">Could not log assessment. Try again.</span>}
                </>
              )}
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={handleResetDefaults}
              >
                {batchProfile ? "Restore original values" : "Reset fields"}
              </button>
              <span className="muted-inline">
                Optional blanks apply API defaults (<code>MonthlyIncome = 5500</code>,{" "}
                <code>NumberOfDependents = 1</code>).
              </span>
            </div>
          </form>
        </section>

        <section className="panel assess-results" aria-labelledby="results-heading" aria-live="polite">
          <h2 id="results-heading">Assessment output</h2>

          {!hasStarted ? (
            <p className="muted-inline" role="status">
              {Object.keys(fieldErrors).length > 0
                ? "Correct the highlighted inputs to update the assessment."
                : remainingSeconds > 0
                  ? `Updating in ${remainingSeconds}s…`
                  : "Updating assessment…"}
            </p>
          ) : (
            <div className="results-stack">
              {/* Primary probability & Conformal uncertainty */}
              <div className="result-section">
                {predictPart.status === "loading" ? (
                  <SkeletonBlock variant="reading" lines={3} label="Loading prediction summary" />
                ) : predictPart.status === "error" ? (
                  <ErrorBanner
                    error={predictPart.error}
                    retryAfterSeconds={remainingSeconds}
                    title="Prediction failed"
                    onRetry={() => lastAssessedProfile && void runAssessment(lastAssessedProfile)}
                  />
                ) : predictPart.data ? (
                  <>
                    <div className="reading-header">
                      <div>
                        <div className="reading-label">Chance of falling seriously behind on payments within two years</div>
                        <div className="reading-figure measured" data-testid="assess-prob">
                          {formatPctPoints(predictPart.data.probability_percentage, 2)}
                        </div>
                        {appliedDefaults.length > 0 ? (
                          <p className="field-helper">
                            Substituted API defaults: <code>{appliedDefaults.join(", ")}</code>
                          </p>
                        ) : null}
                      </div>
                      <div className="reading-badges">
                        <span
                          className={`chip ${
                            predictPart.data.risk_category === "Low Risk"
                              ? "chip--ok"
                              : predictPart.data.risk_category === "Medium Risk"
                                ? "chip--accent"
                                : "chip--bad"
                          }`}
                        >
                          {predictPart.data.risk_category}
                        </span>
                        <span className="reading-support">{predictPart.data.decision_support}</span>
                      </div>
                    </div>

                    {lastAssessedProfile ? (
                      <PlainRiskExplanation
                        prediction={predictPart.data}
                        profile={lastAssessedProfile}
                        factors={explainPart.data?.top_contributing_factors}
                        factorsUnavailable={explainPart.status === "error"}
                      />
                    ) : null}

                    {conformalPart.status === "loading" ? (
                      <SkeletonBlock variant="panel" lines={2} label="Loading conformal bounds" />
                    ) : conformalPart.status === "error" ? (
                      <ErrorBanner
                        error={conformalPart.error}
                        title="Conformal interval unavailable"
                      />
                    ) : conformalPart.data ? (
                      <div className="conformal-strip">
                        <span className="conformal-strip__label">
                          Split-conformal interval ({Math.round(conformalPart.data.confidence_percentage)}% target coverage)
                        </span>
                        <span className="measured conformal-strip__val">
                          [{formatPctPoints(conformalPart.data.lower_bound_pct, 2)},{" "}
                          {formatPctPoints(conformalPart.data.upper_bound_pct, 2)}] · width{" "}
                          {formatPctPoints(conformalPart.data.interval_width * 100, 1)}
                        </span>
                      </div>
                    ) : null}

                    <DecisionRuler
                      probability={predictPart.data.probability}
                      thresholds={thresholds}
                      conformal={conformalPart.data}
                    />
                  </>
                ) : null}
              </div>

              {/* SHAP Local Explanations */}
              <div className="result-section">
                <h3>Local SHAP attributions</h3>
                <p className="muted-text">
                  Contributions in model log-odds (margin) relative to the background population.
                </p>
                {explainPart.status === "loading" ? (
                  <SkeletonBlock variant="panel" lines={5} label="Computing SHAP contributions" />
                ) : explainPart.status === "error" ? (
                  <ErrorBanner error={explainPart.error} title="SHAP explanation failed" />
                ) : explainPart.data ? (
                  <ShapDriversChart factors={explainPart.data.top_contributing_factors} />
                ) : null}
              </div>

              {/* Constrained Counterfactual Recourse */}
              <div className="result-section">
                <h3>Minimal-cost constrained recourse</h3>
                {recoursePart.status === "loading" ? (
                  <SkeletonBlock variant="table" lines={4} label="Searching constrained recourse" />
                ) : recoursePart.status === "error" ? (
                  <ErrorBanner error={recoursePart.error} title="Recourse search failed" />
                ) : recoursePart.data ? (
                  <div className="recourse-block">
                    <div className="recourse-summary">
                      <span
                        className={`chip ${
                          recoursePart.data.already_eligible || recoursePart.data.is_recourse_found
                            ? "chip--ok"
                            : "chip--bad"
                        }`}
                      >
                        {recoursePart.data.already_eligible
                          ? "Already within target threshold"
                          : recoursePart.data.is_recourse_found
                            ? "Feasible recourse found"
                            : "Target not reached within constraints"}
                      </span>
                      <span className="measured">
                        {formatPctPoints(recoursePart.data.original_probability_pct, 2)} &rarr;{" "}
                        {formatPctPoints(recoursePart.data.counterfactual_probability_pct, 2)} (target
                        &le; {formatPctPoints(recoursePart.data.target_probability * 100, 0)}, cost{" "}
                        {recoursePart.data.total_cost.toFixed(2)})
                      </span>
                    </div>

                    {recoursePart.data.delta_table.length > 0 ? (
                      <div className="table-scroll">
                        <table className="data-table">
                          <caption className="sr-only">Counterfactual recourse attribute deltas</caption>
                          <thead>
                            <tr>
                              <th scope="col">Feature</th>
                              <th scope="col">Original</th>
                              <th scope="col">Target Recourse</th>
                              <th scope="col">Direction</th>
                            </tr>
                          </thead>
                          <tbody>
                            {recoursePart.data.delta_table.map((row, idx) => (
                              <tr key={idx}>
                                <td>
                                  <code>{safeCell(row.Feature)}</code>
                                </td>
                                <td className="measured">{safeCell(row.Original)}</td>
                                <td className="measured">{safeCell(row["Target Recourse"])}</td>
                                <td>{safeCell(row["Change Direction"])}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <p className="muted-text">
                        No mutable attribute modifications are required (<code>age</code> and{" "}
                        <code>NumberOfDependents</code> stay fixed).
                      </p>
                    )}
                  </div>
                ) : null}
              </div>
            </div>
          )}
        </section>
      </div>

      {hasStarted && (
        <section className="panel assessment-story" aria-labelledby="story-title">
          <h2 id="story-title">SHAP-grounded narrative</h2>
          {narrativePart.status === "loading" ? (
            <SkeletonBlock variant="panel" lines={4} label="Generating narrative" />
          ) : narrativePart.status === "error" ? (
            <ErrorBanner error={narrativePart.error} title="Narrative unavailable" />
          ) : narrativePart.data ? (
            <div className="narrative-box">
              <div className="narrative-box__headline">
                {narrativePart.data.executive_headline}
              </div>
              <p className="narrative-box__rec">
                <strong>Underwriting context:</strong>{" "}
                {narrativePart.data.underwriting_recommendation}
              </p>
              <div className="narrative-lists">
                <div>
                  <h4>Risk-increasing drivers</h4>
                  <ul>
                    {narrativePart.data.key_risk_drivers.length > 0 ? (
                      narrativePart.data.key_risk_drivers.map((item, i) => (
                        <li key={i}>{renderFormattedDriver(item)}</li>
                      ))
                    ) : (
                      <li>No major risk-increasing drivers flagged.</li>
                    )}
                  </ul>
                </div>
                <div>
                  <h4>Mitigating factors</h4>
                  <ul>
                    {narrativePart.data.key_strengths.length > 0 ? (
                      narrativePart.data.key_strengths.map((item, i) => (
                        <li key={i}>{renderFormattedDriver(item)}</li>
                      ))
                    ) : (
                      <li>No strong mitigating factors flagged.</li>
                    )}
                  </ul>
                </div>
              </div>
              <details className="assessment-summary">
                <summary>Full written explanation</summary>
                <p className="narrative-box__summary">
                  {narrativePart.data.plain_english_summary}
                </p>
              </details>
            </div>
          ) : null}
        </section>
      )}

      <div className="disclaimer-box" role="note" aria-label="Prototype scope disclaimer">
        {predictPart.data?.disclaimer || API_APP_DISCLAIMER}
      </div>
    </div>
  );
}
