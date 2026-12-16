import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { API_APP_DISCLAIMER, APPLICANT_FIELD_ORDER } from "@shared/openapi-constraints";
import type {
  ApplicantProfile,
  DecisionThresholdsResponse,
  SinglePredictionResponse,
} from "@shared/types";
import { api, ApiClientError, isAbortError } from "../api/client";
import { DecisionRuler } from "../components/DecisionRuler";
import { ErrorBanner } from "../components/ErrorBanner";
import { SkeletonBlock } from "../components/Skeletons";
import {
  classifyProbabilityBand,
  FIELD_UI_META,
  getConstraint,
  profileToDraft,
  validateAndBuildProfile,
  type ApplicantDraft,
  type ApplicantFieldKey,
} from "../domain/applicant";
import { formatPctPoints, formatSignedPctPoints } from "../domain/format";
import { useRateLimitCountdown } from "../hooks/useRateLimitCountdown";

interface WhatIfViewProps {
  draft: ApplicantDraft;
  onDraftChange: (next: ApplicantDraft) => void;
}

export function WhatIfView({ draft, onDraftChange }: WhatIfViewProps) {
  const initialValidation = useMemo(() => validateAndBuildProfile(draft), [draft]);
  const [baselineProfile] = useState<ApplicantProfile>(
    () =>
      initialValidation.profile ??
      validateAndBuildProfile(
        profileToDraft({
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
        }),
      ).profile!,
  );

  const [thresholds, setThresholds] = useState<DecisionThresholdsResponse | null>(null);
  const [baselineResult, setBaselineResult] = useState<SinglePredictionResponse | null>(null);
  const [scoredScenario, setScoredScenario] = useState<{
    draft: ApplicantDraft;
    result: SinglePredictionResponse;
  } | null>(null);
  const [loadingBaseline, setLoadingBaseline] = useState(true);
  const [error, setError] = useState<ApiClientError | null>(null);

  const { remainingSeconds, startCountdown } = useRateLimitCountdown();
  const modifiedAbortRef = useRef<AbortController | null>(null);

  const fetchBaseline = useCallback(() => {
    const controller = new AbortController();
    setLoadingBaseline(true);
    setError(null);
    Promise.all([
      api.simulate(baselineProfile, controller.signal),
      api.getThresholds(controller.signal).catch(() => null),
    ])
      .then(([pred, thr]) => {
        if (controller.signal.aborted) return;
        setBaselineResult(pred);
        if (thr) setThresholds(thr);
        setLoadingBaseline(false);
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        const parsed =
          err instanceof ApiClientError
            ? err
            : new ApiClientError({ kind: "network", message: "Unable to score baseline." });
        if (parsed.kind === "rate_limit" && parsed.retryAfterSeconds) {
          startCountdown(parsed.retryAfterSeconds);
        }
        setError(parsed);
        setLoadingBaseline(false);
      });
    return () => controller.abort();
  }, [baselineProfile, startCountdown]);

  useEffect(() => {
    return fetchBaseline();
  }, [fetchBaseline]);

  // Debounced modified prediction cancelling any prior in-flight request
  useEffect(() => {
    const { profile } = validateAndBuildProfile(draft);
    if (!profile || !baselineResult) return;

    const isIdentical = APPLICANT_FIELD_ORDER.every((k) => profile[k] === baselineProfile[k]);
    setError(null);
    if (isIdentical) return;

    const timer = window.setTimeout(() => {
      modifiedAbortRef.current?.abort();
      const controller = new AbortController();
      modifiedAbortRef.current = controller;
      setError(null);

      api
        .simulate(profile, controller.signal)
        .then((pred) => {
          if (controller.signal.aborted) return;
          setScoredScenario({ draft, result: pred });
        })
        .catch((err) => {
          if (isAbortError(err) || controller.signal.aborted) return;
          const parsed =
            err instanceof ApiClientError
              ? err
              : new ApiClientError({ kind: "network", message: "Simulation request failed." });
          if (parsed.kind === "rate_limit" && parsed.retryAfterSeconds) {
            startCountdown(parsed.retryAfterSeconds);
          }
          setError(parsed);
        });
    }, 220);

    return () => {
      window.clearTimeout(timer);
      modifiedAbortRef.current?.abort();
    };
  }, [draft, baselineProfile, baselineResult, startCountdown]);

  const handleSliderOrStepper = (key: ApplicantFieldKey, rawVal: string) => {
    onDraftChange({ ...draft, [key]: rawVal });
  };

  const handleReset = () => {
    modifiedAbortRef.current?.abort();
    onDraftChange(profileToDraft(baselineProfile));
  };

  const { profile: currentProfile, errors: draftErrors } = validateAndBuildProfile(draft);
  const matchesBaseline = currentProfile && APPLICANT_FIELD_ORDER.every(
    key => currentProfile[key] === baselineProfile[key],
  );
  const modifiedResult = matchesBaseline ? baselineResult
    : scoredScenario?.draft === draft ? scoredScenario.result : null;
  const deltaPp =
    baselineResult && modifiedResult
      ? modifiedResult.probability_percentage - baselineResult.probability_percentage
      : null;

  const modifiedBand = modifiedResult
    ? classifyProbabilityBand(modifiedResult.probability, thresholds)
    : null;

  return (
    <div className="screen-stack">
      <div className="screen-head">
        <div>
          <h1>What-If Scenario Simulator</h1>
          <p className="screen-lead">
            Change an applicant detail to see how the estimated risk shifts from the original score.
          </p>
        </div>
        <button type="button" className="btn btn--secondary" onClick={handleReset}>
          Reset to baseline
        </button>
      </div>

      {error ? (
        <ErrorBanner
          error={error}
          retryAfterSeconds={remainingSeconds}
          title="Simulation request failed"
          onRetry={fetchBaseline}
        />
      ) : null}

      <div className="whatif-layout">
        <section className="panel" aria-labelledby="whatif-controls-heading">
          <h2 id="whatif-controls-heading">Scenario levers</h2>
          <div className="slider-list">
            {APPLICANT_FIELD_ORDER.map((key) => {
              const meta = FIELD_UI_META[key];
              const constraint = getConstraint(key);
              const rawVal = draft[key] ?? "";
              const numVal = rawVal === "" ? (constraint.default ?? 0) : Number(rawVal);
              const clampedSlider = Number.isFinite(numVal)
                ? Math.max(meta.sliderMin, Math.min(meta.sliderMax, numVal))
                : meta.sliderMin;
              const fieldErr = draftErrors[key];

              return (
                <div key={key} className="slider-item">
                  <div className="slider-item__head">
                    <label htmlFor={`whatif-num-${key}`} className="form-field__label">
                      <span>
                        {meta.label}
                        {meta.immutableInRecourse ? " (fixed in recourse)" : ""}
                      </span>
                      <span className="form-field__unit">{meta.unit}</span>
                    </label>
                    <input
                      id={`whatif-num-${key}`}
                      type="number"
                      step={meta.sliderStep}
                      min={constraint.min ?? undefined}
                      max={constraint.max ?? undefined}
                      value={rawVal}
                      onChange={(e) => handleSliderOrStepper(key, e.target.value)}
                      className="text-input text-input--compact"
                      aria-label={`${meta.label} numeric value`}
                      aria-invalid={Boolean(fieldErr)}
                      aria-describedby={fieldErr ? `whatif-error-${key}` : undefined}
                    />
                  </div>
                  <input
                    id={`whatif-range-${key}`}
                    type="range"
                    min={meta.sliderMin}
                    max={meta.sliderMax}
                    step={meta.sliderStep}
                    value={clampedSlider}
                    onChange={(e) => handleSliderOrStepper(key, e.target.value)}
                    aria-label={`${meta.label} slider`}
                    className="range-input"
                  />
                  {fieldErr ? <p className="field-error" id={`whatif-error-${key}`}>{fieldErr}</p> : null}
                </div>
              );
            })}
          </div>
        </section>

        <section className="panel" aria-labelledby="whatif-comparison-heading" aria-live="polite">
          <h2 id="whatif-comparison-heading">Baseline vs. modified comparison</h2>

          {loadingBaseline ? (
            <SkeletonBlock variant="reading" lines={4} label="Scoring baseline applicant" />
          ) : baselineResult && modifiedResult ? (
            <div className="results-stack">
              <div className="compare-grid">
                <div className="compare-cell">
                  <span className="compare-cell__title">Original baseline</span>
                  <div className="reading-figure measured" data-testid="whatif-baseline-prob">
                    {formatPctPoints(baselineResult.probability_percentage, 2)}
                  </div>
                  <span className="muted-inline">{baselineResult.risk_category}</span>
                </div>

                <div className="compare-cell compare-cell--active">
                  <span className="compare-cell__title">
                    Modified scenario
                  </span>
                  <div className="reading-figure measured" data-testid="whatif-modified-prob">
                    {formatPctPoints(modifiedResult.probability_percentage, 2)}
                  </div>
                  <span className="muted-inline">
                    {modifiedBand ? modifiedBand.label : modifiedResult.risk_category} ·{" "}
                    <span
                      className={`measured ${
                        deltaPp !== null && deltaPp < 0
                          ? "measured--ok"
                          : deltaPp !== null && deltaPp > 0
                            ? "measured--bad"
                            : ""
                      }`}
                    >
                      {formatSignedPctPoints(deltaPp, 2)}
                    </span>
                  </span>
                </div>
              </div>

              <DecisionRuler
                probability={modifiedResult.probability}
                baselineProbability={baselineResult.probability}
                thresholds={thresholds}
                compact
              />

              <div className="diff-summary">
                <h3>Changed attributes</h3>
                {currentProfile ? (
                  (() => {
                    const changed = APPLICANT_FIELD_ORDER.filter(
                      (k) => currentProfile[k] !== baselineProfile[k],
                    );
                    if (changed.length === 0) {
                      return (
                        <p className="muted-text">
                          Inputs match the baseline profile. Move any slider or stepper to inspect
                          the shift.
                        </p>
                      );
                    }
                    return (
                      <div className="table-scroll">
                        <table className="data-table">
                          <caption className="sr-only">Modified attributes compared to baseline</caption>
                          <thead>
                            <tr>
                              <th scope="col">Attribute</th>
                              <th scope="col">Original</th>
                              <th scope="col">Modified</th>
                            </tr>
                          </thead>
                          <tbody>
                            {changed.map((k) => (
                              <tr key={k}>
                                <td>{FIELD_UI_META[k].label}</td>
                                <td className="measured">{String(baselineProfile[k] ?? "—")}</td>
                                <td className="measured">{String(currentProfile[k] ?? "—")}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    );
                  })()
                ) : (
                  <p className="field-error">
                    Fix out-of-range inputs before the modified score refreshes.
                  </p>
                )}
              </div>
            </div>
          ) : baselineResult ? (
            <div className="compare-grid">
              <div className="compare-cell">
                <span className="compare-cell__title">Original baseline</span>
                <div className="reading-figure measured" data-testid="whatif-baseline-prob">
                  {formatPctPoints(baselineResult.probability_percentage, 2)}
                </div>
                <span className="muted-inline">{baselineResult.risk_category}</span>
              </div>
              <div className="compare-cell">
                <span className="compare-cell__title">Modified scenario</span>
                <p className="muted-text">{!currentProfile ? "Correct the highlighted inputs to update the score."
                  : error ? "Scenario score unavailable." : "Updating score…"}</p>
              </div>
            </div>
          ) : null}

          <div className="disclaimer-box" role="note">
            {API_APP_DISCLAIMER}
          </div>
        </section>
      </div>
    </div>
  );
}
