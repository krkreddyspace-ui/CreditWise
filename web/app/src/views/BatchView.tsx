import { useEffect, useMemo, useRef, useState } from "react";
import { MAX_BATCH_SIZE } from "@shared/openapi-constraints";
import type { ApplicantProfile, SinglePredictionResponse } from "@shared/types";
import { api, ApiClientError, isAbortError } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorBanner } from "../components/ErrorBanner";
import { DownloadIcon } from "../components/Icons";
import { SkeletonBlock } from "../components/Skeletons";
import {
  buildPreloadedPortfolioRows,
  buildSampleBatchCsv,
  buildScoredBatchCsv,
  MAX_CSV_BYTES,
  parseAndValidateApplicantCsv,
  type CsvRowError,
} from "../domain/csv";
import { formatInt, formatPctPoints } from "../domain/format";
import { useRateLimitCountdown } from "../hooks/useRateLimitCountdown";

import { profileToDraft } from "../domain/applicant";
import { AssessView } from "./AssessView";

type RiskFilter = "ALL" | "Low Risk" | "Medium Risk" | "High Risk";
type SortColumn = "row" | "probability" | "risk";

interface ScoredRow {
  rowIndex: number;
  applicant: ApplicantProfile;
  prediction: SinglePredictionResponse;
}

const PAGE_SIZE = 50;

function ApplicantDialog({ row, onClose }: { row: ScoredRow; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(() => profileToDraft(row.applicant));

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  return (
    <dialog ref={dialog} className="batch-detail" aria-labelledby="batch-detail-title" onClose={onClose}>
      <div className="batch-detail__bar">
        <button type="button" className="btn btn--secondary btn--sm" onClick={() => dialog.current?.close()}>
          ← Back to batch results
        </button>
        <strong id="batch-detail-title">Applicant · Row {row.rowIndex}</strong>
        <span className="muted-inline">
          Original score {formatPctPoints(row.prediction.probability_percentage, 2)} · {row.prediction.risk_category}
        </span>
      </div>
      <AssessView
        batchProfile={row.applicant}
        draft={draft}
        onDraftChange={setDraft}
        onLoadProfile={(profile) => {
          const next = profileToDraft(profile);
          setDraft(next);
          return next;
        }}
      />
    </dialog>
  );
}

export function BatchView() {
  const [selectedRow, setSelectedRow] = useState<ScoredRow | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [phase, setPhase] = useState<"idle" | "parsing" | "scoring" | "done">("idle");
  const [parseProgress, setParseProgress] = useState<{ done: number; total: number }>({
    done: 0,
    total: 0,
  });
  const [headerError, setHeaderError] = useState<string | null>(null);
  const [rowErrors, setRowErrors] = useState<CsvRowError[]>([]);
  const [scoredRows, setScoredRows] = useState<ScoredRow[]>([]);
  const [monitoringSaved, setMonitoringSaved] = useState<boolean | null>(null);
  const [apiError, setApiError] = useState<ApiClientError | null>(null);

  const [riskFilter, setRiskFilter] = useState<RiskFilter>("ALL");
  const [sortCol, setSortCol] = useState<SortColumn>("row");
  const [sortAsc, setSortAsc] = useState(true);
  const [page, setPage] = useState(1);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const busyRef = useRef(false);
  const rateLimit = useRateLimitCountdown();

  const scoreValidRows = async (validRows: ApplicantProfile[], simulation = false) => {
    setPhase("scoring");
    try {
      const response = await api.predictBatch(validRows, simulation);
      if (response.predictions.length !== validRows.length) {
        throw new Error("The server returned an incomplete set of predictions.");
      }
      const merged: ScoredRow[] = validRows.map((applicant, idx) => ({
        rowIndex: idx + 1,
        applicant,
        prediction: response.predictions[idx],
      }));
      setScoredRows(merged);
      setMonitoringSaved(response.monitoring_saved ?? null);
      setPhase("done");
    } catch (err) {
      if (!isAbortError(err)) {
        const parsedErr =
          err instanceof ApiClientError
            ? err
            : new ApiClientError({ kind: "network", message: err instanceof Error ? err.message : "Batch prediction failed." });
        if (parsedErr.kind === "rate_limit" && parsedErr.retryAfterSeconds) {
          rateLimit.startCountdown(parsedErr.retryAfterSeconds);
        }
        setApiError(parsedErr);
      }
      setPhase("idle");
    }
  };

  const processCsvText = async (name: string, text: string) => {
    setFileName(name);
    setPhase("parsing");
    setHeaderError(null);
    setRowErrors([]);
    setScoredRows([]);
    setApiError(null);
    setPage(1);
    setRiskFilter("ALL");

    const parsed = await parseAndValidateApplicantCsv(text, (done, total) => {
      setParseProgress({ done, total });
    });

    if (parsed.headerError) {
      setHeaderError(parsed.headerError);
      setPhase("idle");
      return;
    }

    setRowErrors(parsed.errors);
    if (parsed.validRows.length === 0) {
      setPhase("idle");
      return;
    }

    await scoreValidRows(parsed.validRows);
  };

  const handleLoadPreloadedPortfolio = async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    setFileName("Preloaded illustrative portfolio (250 synthetic rows, seed=42)");
    setHeaderError(null);
    setRowErrors([]);
    setScoredRows([]);
    setApiError(null);
    setPage(1);
    setRiskFilter("ALL");
    try {
      const sampleRows = buildPreloadedPortfolioRows(250);
      await scoreValidRows(sampleRows, true);
    } finally {
      busyRef.current = false;
    }
  };

  const handleFile = async (file: File | undefined) => {
    if (!file || busyRef.current) return;
    busyRef.current = true;
    setFileName(file.name);
    setHeaderError(null);
    setRowErrors([]);
    setScoredRows([]);
    setApiError(null);
    setPhase("parsing");
    setParseProgress({ done: 0, total: 0 });
    try {
    const isCsvName = file.name.toLowerCase().endsWith(".csv");
    const isCsvMime =
      file.type === "" ||
      file.type === "text/csv" ||
      file.type === "application/csv" ||
      file.type === "application/vnd.ms-excel";
    if (!isCsvName && !isCsvMime) {
      setHeaderError("Unsupported file type. Upload a UTF-8 .csv file.");
      setPhase("idle");
      return;
    }
    if (file.size > MAX_CSV_BYTES) {
      setHeaderError("Selected CSV exceeds the 2 MB upload limit.");
      setPhase("idle");
      return;
    }
    const text = await file.text();
    await processCsvText(file.name, text);
    } catch {
      setHeaderError("Unable to read or validate this file. Please try again.");
      setPhase("idle");
    } finally {
      busyRef.current = false;
    }
  };

  const handleDownloadTemplate = () => {
    const csv = buildSampleBatchCsv();
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "creditwise_batch_template.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleExportResults = () => {
    const csv = buildScoredBatchCsv(
      scoredRows.map((r) => r.applicant),
      scoredRows.map((r) => r.prediction),
    );
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "creditwise_batch_predictions.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const summaryCounts = useMemo(() => {
    let low = 0;
    let med = 0;
    let high = 0;
    for (const row of scoredRows) {
      if (row.prediction.risk_category === "Low Risk") low++;
      else if (row.prediction.risk_category === "Medium Risk") med++;
      else high++;
    }
    return { total: scoredRows.length, low, med, high };
  }, [scoredRows]);

  const filteredSorted = useMemo(() => {
    const filtered =
      riskFilter === "ALL"
        ? scoredRows
        : scoredRows.filter((r) => r.prediction.risk_category === riskFilter);
    return [...filtered].sort((a, b) => {
      let cmp = 0;
      if (sortCol === "row") {
        cmp = a.rowIndex - b.rowIndex;
      } else if (sortCol === "probability") {
        cmp = a.prediction.probability - b.prediction.probability;
      } else {
        cmp = a.prediction.risk_category.localeCompare(b.prediction.risk_category);
      }
      return sortAsc ? cmp : -cmp;
    });
  }, [scoredRows, riskFilter, sortCol, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(filteredSorted.length / PAGE_SIZE));
  const currentPage = Math.min(page, totalPages);
  const pagedRows = filteredSorted.slice(
    (currentPage - 1) * PAGE_SIZE,
    currentPage * PAGE_SIZE,
  );

  const toggleSort = (col: SortColumn) => {
    if (sortCol === col) {
      setSortAsc((prev) => !prev);
    } else {
      setSortCol(col);
      setSortAsc(col === "row");
    }
  };

  return (
    <div className="screen-stack">
      {selectedRow && <ApplicantDialog row={selectedRow} onClose={() => setSelectedRow(null)} />}
      <div className="screen-head">
        <div>
          <h1>Portfolio Batch Scoring</h1>
          <p className="screen-lead">
            Upload a CSV of up to <span className="measured">{formatInt(MAX_BATCH_SIZE)}</span>{" "}
            applicants for single-pipeline vectorized scoring, validation, and export.
          </p>
        </div>
        <div className="head-actions">
          <button
            type="button"
            className="btn btn--primary"
            disabled={phase === "parsing" || phase === "scoring"}
            onClick={() => void handleLoadPreloadedPortfolio()}
          >
            Load preloaded portfolio (250 rows)
          </button>
          <button type="button" className="btn btn--secondary" onClick={handleDownloadTemplate}>
            <DownloadIcon />
            <span>Download template CSV</span>
          </button>
          {scoredRows.length > 0 ? (
            <button type="button" className="btn btn--secondary" onClick={handleExportResults}>
              <DownloadIcon />
              <span>Export results CSV</span>
            </button>
          ) : null}
        </div>
      </div>

      <section className="panel" aria-labelledby="upload-heading">
        <h2 id="upload-heading">CSV upload</h2>
        <div
          className={`dropzone ${dragActive ? "dropzone--active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            if (!busyRef.current) setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            void handleFile(e.dataTransfer.files[0]);
          }}
        >
          <p className="dropzone__title">
            {fileName ? `Selected file: ${fileName}` : "Drop a CSV file here or browse from disk"}
          </p>
          <p className="muted-text">
            Required headers match OpenAPI <code>ApplicantProfile</code> (max {MAX_BATCH_SIZE} rows
            per run).
          </p>
          <input
            ref={fileInputRef}
            id="batch-csv-input"
            type="file"
            accept=".csv,text/csv"
            className="sr-only"
            disabled={phase === "parsing" || phase === "scoring"}
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              void handleFile(file);
            }}
          />
          <button
            type="button"
            className="btn btn--secondary"
            disabled={phase === "parsing" || phase === "scoring"}
            onClick={() => fileInputRef.current?.click()}
          >
            Select CSV file
          </button>
        </div>

        {phase === "parsing" ? (
          <div className="batch-progress" role="status">
            Validating rows ({parseProgress.done} / {parseProgress.total})…
          </div>
        ) : null}
        {phase === "scoring" ? (
          <div className="batch-progress">
            <SkeletonBlock variant="table" lines={4} label="Scoring batch on FastAPI" />
          </div>
        ) : null}

        {headerError ? (
          <ErrorBanner error={headerError} title="CSV validation stopped" />
        ) : null}
        {apiError ? (
          <ErrorBanner
            error={apiError}
            retryAfterSeconds={rateLimit.remainingSeconds}
            title="Batch API call failed"
          />
        ) : null}

        {rowErrors.length > 0 ? (
          <div className="validation-list" role="region" aria-label="Per-row CSV validation errors">
            <h3>
              Row validation issues ({rowErrors.length} error{rowErrors.length === 1 ? "" : "s"} found)
            </h3>
            <div className="table-scroll">
              <table className="data-table">
                <caption className="sr-only">Per-row CSV validation errors</caption>
                <thead>
                  <tr>
                    <th scope="col">CSV Line</th>
                    <th scope="col">Field</th>
                    <th scope="col">Issue</th>
                  </tr>
                </thead>
                <tbody>
                  {rowErrors.slice(0, 100).map((err, i) => (
                    <tr key={`${err.rowNumber}-${err.field}-${i}`}>
                      <td className="measured">{err.rowNumber}</td>
                      <td>
                        <code>{err.field}</code>
                      </td>
                      <td className="error-cell">{err.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {rowErrors.length > 100 ? (
              <p className="muted-text">Showing first 100 of {rowErrors.length} row errors.</p>
            ) : null}
          </div>
        ) : null}
      </section>

      <section className="panel" aria-labelledby="batch-results-heading">
        <h2 id="batch-results-heading">Batch results</h2>

        {scoredRows.length === 0 && phase === "idle" ? (
          <EmptyState
            heading="No batch predictions yet"
            whatAppearsHere="A filterable, sortable table of predicted delinquency probabilities and risk bands will appear here after uploading a validated CSV or loading the preloaded 250-row sample portfolio."
            whyItMatters="Vectorized batch scoring evaluates up to 1,000 rows in one API call without locking the interface."
            action={
              <div className="head-actions">
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => void handleLoadPreloadedPortfolio()}
                >
                  Load preloaded portfolio (250 rows)
                </button>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={handleDownloadTemplate}
                >
                  Download sample template
                </button>
              </div>
            }
          />
        ) : scoredRows.length > 0 ? (
          <div className="results-stack">
            {monitoringSaved === false && (
              <p role="alert">Scoring succeeded, but the database could not save the monitoring totals.</p>
            )}
            {monitoringSaved && <p role="status">Batch totals saved to monitoring.</p>}
            <dl className="kv-grid">
              <div className="kv-item">
                <dt>Scored rows</dt>
                <dd className="measured">{formatInt(summaryCounts.total)}</dd>
              </div>
              <div className="kv-item">
                <dt>Low risk</dt>
                <dd className="measured measured--ok">{formatInt(summaryCounts.low)}</dd>
              </div>
              <div className="kv-item">
                <dt>Medium risk</dt>
                <dd className="measured">{formatInt(summaryCounts.med)}</dd>
              </div>
              <div className="kv-item">
                <dt>High risk</dt>
                <dd className="measured measured--bad">{formatInt(summaryCounts.high)}</dd>
              </div>
            </dl>

            <div className="filter-bar" role="group" aria-label="Filter predictions by risk band">
              {(["ALL", "Low Risk", "Medium Risk", "High Risk"] as const).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  aria-pressed={riskFilter === opt}
                  className={`chip-btn ${riskFilter === opt ? "chip-btn--active" : ""}`}
                  onClick={() => {
                    setRiskFilter(opt);
                    setPage(1);
                  }}
                >
                  {opt === "ALL" ? "All bands" : opt}
                </button>
              ))}
              <span className="batch-hint muted-inline">Select a row to see applicant values and risk factors.</span>
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <caption className="sr-only">Scored batch applicants</caption>
                <thead>
                  <tr>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleSort("row")}
                      >
                        Row {sortCol === "row" ? (sortAsc ? "↑" : "↓") : ""}
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleSort("probability")}
                      >
                        Delinquency Prob {sortCol === "probability" ? (sortAsc ? "↑" : "↓") : ""}
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleSort("risk")}
                      >
                        Risk Band {sortCol === "risk" ? (sortAsc ? "↑" : "↓") : ""}
                      </button>
                    </th>
                    <th scope="col">Decision Support</th>
                    <th scope="col">Utilization</th>
                    <th scope="col">Age</th>
                  </tr>
                </thead>
                <tbody>
                  {pagedRows.map((row) => (
                    <tr key={row.rowIndex} className="batch-result" onClick={(event) => {
                      event.currentTarget.querySelector("button")?.focus({ preventScroll: true });
                      setSelectedRow(row);
                    }}>
                      <td>
                        <button
                          type="button"
                          className="batch-result__open measured"
                          aria-label={`View details for row ${row.rowIndex}`}
                          aria-haspopup="dialog"
                        >
                          {row.rowIndex} <span aria-hidden="true"><i className="go-arrow" aria-hidden="true" /></span>
                        </button>
                      </td>
                      <td className="measured">
                        {formatPctPoints(row.prediction.probability_percentage, 2)}
                      </td>
                      <td>
                        <span
                          className={`chip ${
                            row.prediction.risk_category === "Low Risk"
                              ? "chip--ok"
                              : row.prediction.risk_category === "Medium Risk"
                                ? "chip--accent"
                                : "chip--bad"
                          }`}
                        >
                          {row.prediction.risk_category}
                        </span>
                      </td>
                      <td>{row.prediction.decision_support}</td>
                      <td className="measured">
                        {row.applicant.RevolvingUtilizationOfUnsecuredLines.toFixed(2)}
                      </td>
                      <td className="measured">{row.applicant.age}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {totalPages > 1 ? (
              <div className="pagination-bar">
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  disabled={currentPage <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  Previous
                </button>
                <span className="measured">
                  Page {currentPage} of {totalPages}
                </span>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  disabled={currentPage >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                >
                  Next
                </button>
              </div>
            ) : null}
          </div>
        ) : null}
      </section>
    </div>
  );
}
