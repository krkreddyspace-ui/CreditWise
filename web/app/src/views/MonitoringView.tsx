import { useCallback, useEffect, useState } from "react";
import type { DriftReportResponse } from "@shared/types";
import { api, ApiClientError, isAbortError } from "../api/client";
import type { ConsoleRouteId } from "../components/AppShell";
import { EmptyState } from "../components/EmptyState";
import { ErrorBanner } from "../components/ErrorBanner";
import { SkeletonBlock } from "../components/Skeletons";
import { formatInt } from "../domain/format";
import { useRateLimitCountdown } from "../hooks/useRateLimitCountdown";

interface MonitoringViewProps {
  onNavigate: (route: ConsoleRouteId) => void;
}

export function MonitoringView({ onNavigate }: MonitoringViewProps) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiClientError | null>(null);
  const [data, setData] = useState<DriftReportResponse | null>(null);
  const { remainingSeconds, startCountdown } = useRateLimitCountdown();

  const loadDrift = useCallback(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    api
      .getMonitoringDrift(controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setData(res);
        setLoading(false);
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        const parsed =
          err instanceof ApiClientError
            ? err
            : new ApiClientError({ kind: "network", message: "Unable to load drift telemetry." });
        if (parsed.kind === "rate_limit" && parsed.retryAfterSeconds) {
          startCountdown(parsed.retryAfterSeconds);
        }
        setError(parsed);
        setLoading(false);
      });

    return () => controller.abort();
  }, [startCountdown]);

  useEffect(() => {
    return loadDrift();
  }, [loadDrift]);

  return (
    <div className="screen-stack">
      <div className="screen-head">
        <div>
          <h1>Drift &amp; PSI Monitoring</h1>
          <p className="screen-lead">
            Population Stability Index (PSI) compares 30 days of aggregate counts for the active model against
            the reference training distribution.
          </p>
        </div>
        <button type="button" className="btn btn--secondary" onClick={loadDrift}>
          Refresh drift telemetry
        </button>
      </div>

      {error ? (
        <ErrorBanner
          error={error}
          retryAfterSeconds={remainingSeconds}
          title="Monitoring telemetry unavailable"
          onRetry={loadDrift}
        />
      ) : null}

      <section className="panel" aria-labelledby="monitoring-heading">
        <h2 id="monitoring-heading">Live distribution check</h2>

        {loading ? (
          <SkeletonBlock variant="table" lines={5} label="Loading PSI monitoring metrics" />
        ) : data ? (
          <div className="results-stack">
            <dl className="kv-grid">
              <div className="kv-item">
                <dt>Logged predictions</dt>
                <dd className="measured">{formatInt(data.logged_predictions_count)}</dd>
              </div>
              <div className="kv-item">
                <dt>Warn threshold</dt>
                <dd className="measured">&ge; {data.psi_warn_threshold.toFixed(2)}</dd>
              </div>
              <div className="kv-item">
                <dt>Alert threshold</dt>
                <dd className="measured">&ge; {data.psi_alert_threshold.toFixed(2)}</dd>
              </div>
              <div className="kv-item">
                <dt>Active warnings / alerts</dt>
                <dd className={`measured ${data.alert_count > 0 ? "measured--bad" : "measured--ok"}`}>
                  {formatInt(data.warning_count)} warn / {formatInt(data.alert_count)} alert
                </dd>
              </div>
            </dl>

            {!data.has_drift_data || data.items.length === 0 ? (
              <EmptyState
                heading="No live PSI signals computed yet"
                whatAppearsHere="Per-feature and prediction-score PSI values appear here as soon as applicants are scored through /predict or /predict/batch with a reference distribution file present."
                whyItMatters="Tracking PSI early alerts you before population shift degrades probability calibration or decision thresholds."
                action={
                  <div className="head-actions">
                    <button
                      type="button"
                      className="btn btn--primary"
                      onClick={() => onNavigate("assess")}
                    >
                      Assess an applicant
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary"
                      onClick={() => onNavigate("batch")}
                    >
                      Run a batch CSV
                    </button>
                  </div>
                }
              />
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <caption className="sr-only">Population Stability Index signals and status</caption>
                  <thead>
                    <tr>
                      <th scope="col">Feature / Signal</th>
                      <th scope="col">PSI</th>
                      <th scope="col">Relative Magnitude</th>
                      <th scope="col">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items.map((item) => {
                      const barPct = Math.max(
                        2,
                        Math.min(100, Math.round((item.psi / Math.max(data.psi_alert_threshold * 1.5, 0.4)) * 100)),
                      );
                      const statusUpper = item.status.toUpperCase();
                      const badgeCls =
                        statusUpper === "ALERT"
                          ? "chip--bad"
                          : statusUpper === "WARNING"
                            ? "chip--accent"
                            : "chip--ok";
                      return (
                        <tr key={item.signal}>
                          <td>
                            <code>{item.signal}</code>
                          </td>
                          <td className="measured">{item.psi.toFixed(4)}</td>
                          <td className="psi-bar-cell">
                            <div className="bar-track" aria-hidden="true">
                              <span
                                className={`bar-fill ${
                                  statusUpper === "ALERT"
                                    ? "bar-fill--bad"
                                    : statusUpper === "WARNING"
                                      ? "bar-fill--warn"
                                      : ""
                                }`}
                                style={{ width: `${barPct}%` }}
                              />
                            </div>
                          </td>
                          <td>
                            <span className={`chip ${badgeCls}`}>{item.status}</span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : null}
      </section>
    </div>
  );
}
