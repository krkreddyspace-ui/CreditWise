import { useCallback, useEffect, useState } from "react";
import type {
  FairnessSummaryResponse,
  ModelInfoResponse,
  ResultsSummaryResponse,
  ScorecardSummaryResponse,
} from "@shared/types";
import { api, ApiClientError, isAbortError, type ModelPerformanceResponse } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorBanner } from "../components/ErrorBanner";
import { SkeletonBlock } from "../components/Skeletons";
import { formatDecimal, formatInt, safeCell } from "../domain/format";
import { useRateLimitCountdown } from "../hooks/useRateLimitCountdown";

type ModelTab = "benchmarks" | "calibration" | "scorecard" | "fairness";

export function ModelView() {
  const [tab, setTab] = useState<ModelTab>("benchmarks");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiClientError | null>(null);

  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [modelPerf, setModelPerf] = useState<ModelPerformanceResponse | null>(null);
  const [results, setResults] = useState<ResultsSummaryResponse | null>(null);
  const [scorecard, setScorecard] = useState<ScorecardSummaryResponse | null>(null);
  const [fairness, setFairness] = useState<FairnessSummaryResponse | null>(null);

  const { remainingSeconds, startCountdown } = useRateLimitCountdown();

  const loadAll = useCallback(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    Promise.allSettled([
      api.getModelInfo(controller.signal),
      api.getModelPerformance(controller.signal),
      api.getResultsSummary(controller.signal),
      api.getScorecardSummary(controller.signal),
      api.getFairnessSummary(controller.signal),
    ]).then(([infoRes, perfRes, sumRes, scRes, fairRes]) => {
      if (controller.signal.aborted) return;

      let firstErr: ApiClientError | null = null;
      const takeErr = (res: PromiseSettledResult<unknown>) => {
        if (res.status === "rejected" && !isAbortError(res.reason)) {
          const parsed =
            res.reason instanceof ApiClientError
              ? res.reason
              : new ApiClientError({ kind: "network", message: "Failed to load model data." });
          if (parsed.kind === "rate_limit" && parsed.retryAfterSeconds) {
            startCountdown(parsed.retryAfterSeconds);
          }
          if (!firstErr) firstErr = parsed;
        }
      };

      if (infoRes.status === "fulfilled") setModelInfo(infoRes.value);
      else takeErr(infoRes);

      if (perfRes.status === "fulfilled") setModelPerf(perfRes.value);
      else takeErr(perfRes);

      if (sumRes.status === "fulfilled") setResults(sumRes.value);
      else takeErr(sumRes);

      if (scRes.status === "fulfilled") setScorecard(scRes.value);
      else takeErr(scRes);

      if (fairRes.status === "fulfilled") setFairness(fairRes.value);
      else takeErr(fairRes);

      if (
        infoRes.status === "rejected" &&
        perfRes.status === "rejected" &&
        sumRes.status === "rejected"
      ) {
        setError(firstErr);
      }
      setLoading(false);
    });

    return () => controller.abort();
  }, [startCountdown]);

  useEffect(() => {
    return loadAll();
  }, [loadAll]);

  const blocks = results?.blocks as Record<string, Record<string, unknown>> | undefined;
  const champion = blocks?.champion as Record<string, unknown> | undefined;
  const modelComparisonRows =
    (blocks?.model_comparison?.rows as Array<Record<string, unknown>> | undefined) ??
    modelPerf?.models ??
    [];
  const calComparisonRows =
    (blocks?.calibration?.comparison as Array<Record<string, unknown>> | undefined) ?? [];
  const calSummary =
    (blocks?.calibration?.summary as Record<string, unknown> | undefined) ??
    modelPerf?.calibration ??
    {};
  const conformalBlock =
    (blocks?.conformal as Record<string, unknown> | undefined) ?? modelPerf?.conformal ?? {};
  const conformalCoverage =
    (conformalBlock.coverage as Record<string, Record<string, unknown>> | undefined) ?? {};

  const ivRows = scorecard?.iv_table ?? [];
  const maxIv = ivRows.reduce((m, r) => Math.max(m, Number(r.iv ?? 0)), 0.01);

  const ageGroups = fairness?.age_groups ?? [];
  const dependentsGroups = fairness?.dependents_groups ?? [];
  const mitigationRows = fairness?.mitigation_before_after ?? [];
  const ablationRows = fairness?.age_ablation ?? [];

  const beforeMit = mitigationRows.find((r) => r.Stage === "Before Mitigation");
  const afterMit = mitigationRows.find((r) => r.Stage === "After ThresholdOptimizer");

  const tabOrder: readonly ModelTab[] = [
    "benchmarks",
    "calibration",
    "scorecard",
    "fairness",
  ];

  const handleTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
    let nextIdx = -1;
    if (event.key === "ArrowRight") nextIdx = (currentIdx + 1) % tabOrder.length;
    else if (event.key === "ArrowLeft") nextIdx = (currentIdx - 1 + tabOrder.length) % tabOrder.length;
    else if (event.key === "Home") nextIdx = 0;
    else if (event.key === "End") nextIdx = tabOrder.length - 1;
    if (nextIdx >= 0) {
      event.preventDefault();
      const nextTab = tabOrder[nextIdx];
      setTab(nextTab);
      document.getElementById(`model-tab-${nextTab}`)?.focus();
    }
  };

  return (
    <div className="screen-stack">
      <div className="screen-head">
        <div>
          <h1>Model Intelligence &amp; Audit</h1>
          <p className="screen-lead">
            Benchmark results come from a saved evaluation.
            {results?.results_note ? ` ${results.results_note}` : ""}
          </p>
        </div>
      </div>

      {error ? (
        <ErrorBanner
          error={error}
          retryAfterSeconds={remainingSeconds}
          title="Unable to load model audit data"
          onRetry={loadAll}
        />
      ) : null}

      <div className="subtabs" role="tablist" aria-label="Model inspection sections">
        {(
          [
            ["benchmarks", "Comparison & CIs"],
            ["calibration", "Calibration & Conformal"],
            ["scorecard", "Scorecard & IV"],
            ["fairness", "Fairness & Age Ablation"],
          ] as const
        ).map(([id, label], idx) => (
          <button
            key={id}
            id={`model-tab-${id}`}
            type="button"
            role="tab"
            tabIndex={tab === id ? 0 : -1}
            aria-selected={tab === id}
            className={`subtab ${tab === id ? "subtab--active" : ""}`}
            onClick={() => setTab(id)}
            onKeyDown={(e) => handleTabKeyDown(e, idx)}
          >
            {label}
          </button>
        ))}
      </div>

      {loading ? (
        <section className="panel">
          <SkeletonBlock variant="table" lines={6} label="Loading model intelligence tables" />
        </section>
      ) : tab === "benchmarks" ? (
        <section className="panel" role="tabpanel" aria-label="Comparison and bootstrap confidence intervals">
          <h2>Champion summary &amp; model comparison</h2>
          {champion ? (
            <dl className="kv-grid kv-grid--spaced">
              <div className="kv-item">
                <dt>Champion model</dt>
                <dd>{safeCell(champion.model_name)}</dd>
              </div>
              <div className="kv-item">
                <dt>Test ROC-AUC (95% CI)</dt>
                <dd className="measured">
                  {formatDecimal(Number(champion.roc_auc), 4)}{" "}
                  {Array.isArray(champion.roc_auc_ci)
                    ? `[${Number(champion.roc_auc_ci[0]).toFixed(4)}, ${Number(champion.roc_auc_ci[1]).toFixed(4)}]`
                    : ""}
                </dd>
              </div>
              <div className="kv-item">
                <dt>5-fold CV ROC-AUC</dt>
                <dd className="measured">
                  {formatDecimal(Number(champion.cv_roc_auc_mean), 4)} &plusmn;{" "}
                  {formatDecimal(Number(champion.cv_roc_auc_std), 4)}
                </dd>
              </div>
              <div className="kv-item">
                <dt>KS / PR-AUC / Brier</dt>
                <dd className="measured">
                  {formatDecimal(Number(champion.ks), 4)} / {formatDecimal(Number(champion.pr_auc), 4)} /{" "}
                  {formatDecimal(Number(champion.brier_score), 4)}
                </dd>
              </div>
            </dl>
          ) : modelInfo ? (
            <dl className="kv-grid kv-grid--spaced">
              <div className="kv-item">
                <dt>Loaded model</dt>
                <dd>{modelInfo.best_model_name}</dd>
              </div>
              <div className="kv-item">
                <dt>Engineered features</dt>
                <dd className="measured">{formatInt(modelInfo.feature_count)}</dd>
              </div>
              <div className="kv-item">
                <dt>Active risk thresholds</dt>
                <dd className="measured">
                  {modelInfo.risk_thresholds.low_max.toFixed(2)} /{" "}
                  {modelInfo.risk_thresholds.medium_max.toFixed(2)}
                </dd>
              </div>
            </dl>
          ) : null}

          {modelComparisonRows.length > 0 ? (
            <div className="table-scroll">
              <table className="data-table">
                <caption>{blocks?.model_comparison?.rows ? "Saved benchmark" : "Runtime model metrics"}</caption>
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">CV ROC-AUC</th>
                    <th scope="col">Test ROC-AUC</th>
                    <th scope="col">95% Bootstrap CI</th>
                    <th scope="col">KS</th>
                    <th scope="col">PR-AUC</th>
                    <th scope="col">Brier</th>
                    <th scope="col">Log Loss</th>
                  </tr>
                </thead>
                <tbody>
                  {modelComparisonRows.map((row, idx) => (
                    <tr key={idx}>
                      <td>{safeCell(row.Model ?? row.model_name ?? row.model)}</td>
                      <td className="measured">{safeCell(row["CV ROC-AUC"])}</td>
                      <td className="measured">{safeCell(row["ROC-AUC"] ?? row.roc_auc)}</td>
                      <td className="measured">{safeCell(row["ROC-AUC 95% CI"])}</td>
                      <td className="measured">{safeCell(row.KS ?? row.ks)}</td>
                      <td className="measured">{safeCell(row["PR-AUC"] ?? row.pr_auc)}</td>
                      <td className="measured">{safeCell(row["Brier Score"] ?? row.brier_score)}</td>
                      <td className="measured">{safeCell(row["Log Loss"] ?? row.log_loss)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              heading="Model comparison table unavailable"
              whatAppearsHere="Cross-validation and isolated test benchmarks for all trained models."
              whyItMatters="Shows whether non-linear boosting outperforms regularized logistic regression without overfitting."
            />
          )}
        </section>
      ) : tab === "calibration" ? (
        <section className="panel" role="tabpanel" aria-label="Calibration and conformal coverage">
          <h2>Probability calibration &amp; split-conformal coverage</h2>
          <p>Calibration source: {blocks?.calibration?.summary ? "saved benchmark" : "runtime report"}.
            {" "}Coverage source: {blocks?.conformal ? "saved benchmark" : "runtime report"}.</p>
          {typeof calSummary.conclusion === "string" ? (
            <p className="muted-text">{calSummary.conclusion}</p>
          ) : null}

          {calComparisonRows.length > 0 ? (
            <div className="table-scroll">
              <table className="data-table">
                <caption className="sr-only">Probability calibration comparison by model</caption>
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">Selected Method</th>
                    <th scope="col">Brier Raw</th>
                    <th scope="col">Brier Platt</th>
                    <th scope="col">Brier Isotonic</th>
                    <th scope="col">Log Loss Raw</th>
                    <th scope="col">Applied</th>
                  </tr>
                </thead>
                <tbody>
                  {calComparisonRows.map((row, idx) => (
                    <tr key={idx}>
                      <td>{safeCell(row.Model)}</td>
                      <td>{safeCell(row.Selected_Method)}</td>
                      <td className="measured">{safeCell(row.Brier_Raw)}</td>
                      <td className="measured">{safeCell(row.Brier_Platt)}</td>
                      <td className="measured">{safeCell(row.Brier_Isotonic)}</td>
                      <td className="measured">{safeCell(row.LogLoss_Raw)}</td>
                      <td>{row.Calibration_Applied ? "Yes" : "Retained raw"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted-text">Calibration comparison rows unavailable.</p>
          )}

          {Object.keys(conformalCoverage).length > 0 ? (
            <div className="subpanel-divider">
              <h3>Split-conformal empirical coverage (isolated test split)</h3>
              <div className="table-scroll">
                <table className="data-table">
                  <caption className="sr-only">Split-conformal empirical coverage</caption>
                  <thead>
                    <tr>
                      <th scope="col">Nominal Confidence</th>
                      <th scope="col">Nonconformity Quantile</th>
                      <th scope="col">Empirical Coverage</th>
                      <th scope="col">Mean Interval Width</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(conformalCoverage).map(([lvl, item]) => (
                      <tr key={lvl}>
                        <td className="measured">{lvl}%</td>
                        <td className="measured">{safeCell(item.quantile)}</td>
                        <td className="measured">
                          {item.empirical_coverage !== undefined
                            ? `${(Number(item.empirical_coverage) * 100).toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="measured">{safeCell(item.avg_interval_width)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </section>
      ) : tab === "scorecard" ? (
        <section className="panel" role="tabpanel" aria-label="Scorecard and Information Value">
          <h2>Information Value (IV), Monotonic Constraints &amp; Scorecard</h2>
          {scorecard ? (
            <>
              <p className="muted-text">
                Credit scorecard points use Base Score{" "}
                <span className="measured">{scorecard.base_score}</span>, PDO{" "}
                <span className="measured">{scorecard.pdo}</span>, and Base Odds{" "}
                <span className="measured">{scorecard.base_odds}:1</span>.
              </p>

              {ivRows.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Feature Information Value (single-series ranking)</h3>
                  <ul className="iv-bars" aria-label="Information Value by feature">
                    {ivRows.map((row, i) => {
                      const ivVal = Number(row.iv ?? 0);
                      const pct = Math.max(3, Math.round((ivVal / maxIv) * 100));
                      return (
                        <li key={i} className="iv-bar-row">
                          <div className="iv-bar-row__head">
                            <code>{safeCell(row.feature)}</code>
                            <span className="measured">
                              {ivVal.toFixed(4)} · {safeCell(row.predictive_power)} ({safeCell(row.n_bins)} bins)
                            </span>
                          </div>
                          <div className="bar-track" aria-hidden="true">
                            <span className="bar-fill" style={{ width: `${pct}%` }} />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ) : null}

              {scorecard.monotonic_comparison.length > 0 || scorecard.scorecard_comparison.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Monotonic XGBoost &amp; WoE Logistic Scorecard comparison</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <caption className="sr-only">Monotonic XGBoost and WoE Logistic Scorecard metrics</caption>
                      <thead>
                        <tr>
                          <th scope="col">Variant</th>
                          <th scope="col">Test ROC-AUC</th>
                          <th scope="col">KS</th>
                          <th scope="col">Brier</th>
                          <th scope="col">Log Loss</th>
                        </tr>
                      </thead>
                      <tbody>
                        {scorecard.monotonic_comparison.map((row, idx) => (
                          <tr key={`mono-${idx}`}>
                            <td>{safeCell(row.Model)}</td>
                            <td className="measured">{safeCell(row.Test_ROC_AUC)}</td>
                            <td className="measured">{safeCell(row.KS)}</td>
                            <td className="measured">{safeCell(row.Brier_Score)}</td>
                            <td className="measured">{safeCell(row.Log_Loss)}</td>
                          </tr>
                        ))}
                        {scorecard.scorecard_comparison.map((row, idx) => (
                          <tr key={`sc-${idx}`}>
                            <td>{safeCell(row.model)}</td>
                            <td className="measured">{safeCell(row.roc_auc)}</td>
                            <td className="measured">{safeCell(row.ks)}</td>
                            <td className="measured">{safeCell(row.brier_score)}</td>
                            <td className="measured">{safeCell(row.log_loss)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}

              <div className="subpanel-divider">
                <h3>Odds-derived scorecard bands</h3>
                <div className="table-scroll">
                  <table className="data-table">
                    <caption className="sr-only">Odds-derived scorecard point bands</caption>
                    <thead>
                      <tr>
                        <th scope="col">Score Band</th>
                        <th scope="col">Points Range</th>
                        <th scope="col">Reference Odds (Good:Bad)</th>
                        <th scope="col">Implied PD</th>
                      </tr>
                    </thead>
                    <tbody>
                      {scorecard.score_bands.map((b) => (
                        <tr key={b.band_label}>
                          <td>{b.band_label}</td>
                          <td className="measured">
                            {b.max_score_exclusive !== null && b.max_score_exclusive !== undefined
                              ? `${b.min_score_inclusive}–${b.max_score_exclusive - 1}`
                              : `>= ${b.min_score_inclusive}`}
                          </td>
                          <td className="measured">{b.reference_good_bad_odds.toFixed(1)}:1</td>
                          <td className="measured">{(b.implied_default_prob * 100).toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          ) : (
            <EmptyState
              heading="Scorecard summary unavailable"
              whatAppearsHere="Information Value table, monotonic constraint costs, and score bands."
              whyItMatters="Verifies monotonicity and compares interpretable WoE scoring against tree ensembles."
            />
          )}
        </section>
      ) : (
        <section className="panel" role="tabpanel" aria-label="Fairness audit and age ablation">
          <h2>Age-Group Fairness Audit &amp; Mitigation Trade-off</h2>
          {fairness && fairness.available ? (
            <>
              <p className="fairness-plain-sentence">
                {beforeMit && afterMit
                  ? `Fairlearn ThresholdOptimizer narrowed age-group demographic parity difference from ${safeCell(beforeMit.DP_Diff)} to ${safeCell(afterMit.DP_Diff)}, while equal opportunity difference widened from ${safeCell(beforeMit.EO_Diff)} to ${safeCell(afterMit.EO_Diff)} because equalizing approval rates across groups with different base rates shifts false-negative burden.`
                  : `Group disparities are evaluated consistently at the ${fairness.threshold.toFixed(2)} decision threshold across age brackets and dependent groups.`}
              </p>

              {ageGroups.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Performance across age brackets (threshold {fairness.threshold.toFixed(2)})</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <caption className="sr-only">Age-group fairness performance</caption>
                      <thead>
                        <tr>
                          <th scope="col">Age Group</th>
                          <th scope="col">Samples</th>
                          <th scope="col">Base Default Rate</th>
                          <th scope="col">Selection Rate (95% CI)</th>
                          <th scope="col">Recall / TPR (95% CI)</th>
                          <th scope="col">FPR</th>
                          <th scope="col">ROC-AUC</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ageGroups.map((row, idx) => (
                          <tr key={idx}>
                            <td>{safeCell(row["Age Group"])}</td>
                            <td className="measured">{safeCell(row.n_samples)}</td>
                            <td className="measured">{safeCell(row.default_rate)}</td>
                            <td className="measured">
                              {safeCell(row.selection_rate)} {safeCell(row.sel_rate_95_ci)}
                            </td>
                            <td className="measured">
                              {safeCell(row["recall (TPR)"])} {safeCell(row.tpr_95_ci)}
                            </td>
                            <td className="measured">{safeCell(row.FPR)}</td>
                            <td className="measured">{safeCell(row.roc_auc)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}

              {mitigationRows.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Fairlearn ThresholdOptimizer before / after comparison</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <caption className="sr-only">Fairlearn ThresholdOptimizer before and after comparison</caption>
                      <thead>
                        <tr>
                          <th scope="col">Stage</th>
                          <th scope="col">Age Group</th>
                          <th scope="col">Selection Rate</th>
                          <th scope="col">Recall (TPR)</th>
                          <th scope="col">DP Diff</th>
                          <th scope="col">DP Ratio</th>
                          <th scope="col">EO Diff</th>
                        </tr>
                      </thead>
                      <tbody>
                        {mitigationRows.map((row, idx) => (
                          <tr key={idx}>
                            <td>{safeCell(row.Stage)}</td>
                            <td>{safeCell(row["Age Group"])}</td>
                            <td className="measured">{safeCell(row.selection_rate)}</td>
                            <td className="measured">{safeCell(row["recall (TPR)"])}</td>
                            <td className="measured">{safeCell(row.DP_Diff)}</td>
                            <td className="measured">{safeCell(row.DP_Ratio)}</td>
                            <td className="measured">{safeCell(row.EO_Diff)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}

              {ablationRows.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Age-feature ablation study</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <caption className="sr-only">Age-feature ablation comparison</caption>
                      <thead>
                        <tr>
                          <th scope="col">Variant</th>
                          <th scope="col">ROC-AUC</th>
                          <th scope="col">KS</th>
                          <th scope="col">Brier</th>
                          <th scope="col">DP Diff</th>
                          <th scope="col">EO Diff</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ablationRows.map((row, idx) => (
                          <tr key={idx}>
                            <td>{safeCell(row.Variant)}</td>
                            <td className="measured">{safeCell(row.ROC_AUC)}</td>
                            <td className="measured">{safeCell(row.KS)}</td>
                            <td className="measured">{safeCell(row.Brier_Score)}</td>
                            <td className="measured">{safeCell(row.DP_Diff)}</td>
                            <td className="measured">{safeCell(row.EO_Diff)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}

              {dependentsGroups.length > 0 ? (
                <div className="subpanel-divider">
                  <h3>Dependents group parity</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <caption className="sr-only">Dependents group parity</caption>
                      <thead>
                        <tr>
                          <th scope="col">Dependents Group</th>
                          <th scope="col">Samples</th>
                          <th scope="col">Selection Rate</th>
                          <th scope="col">Recall (TPR)</th>
                          <th scope="col">ROC-AUC</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dependentsGroups.map((row, idx) => (
                          <tr key={idx}>
                            <td>{safeCell(row["Dependents Group"])}</td>
                            <td className="measured">{safeCell(row.n_samples)}</td>
                            <td className="measured">{safeCell(row.selection_rate)}</td>
                            <td className="measured">{safeCell(row["recall (TPR)"])}</td>
                            <td className="measured">{safeCell(row.roc_auc)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}
            </>
          ) : (
            <EmptyState
              heading="Fairness report unavailable"
              whatAppearsHere="Subgroup disparity tables, Fairlearn mitigation trade-offs, and age ablation results."
              whyItMatters="Run python -m src.post_train_analysis to inspect group selection and error-rate trade-offs."
            />
          )}
        </section>
      )}
    </div>
  );
}
