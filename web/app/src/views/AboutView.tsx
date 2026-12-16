import contact from "@shared/contact.json";
import { useCallback, useEffect, useState } from "react";
import { API_APP_DISCLAIMER } from "@shared/openapi-constraints";
import type { ResultsSummaryResponse, VersionResponse } from "@shared/types";
import { api, ApiClientError, isAbortError } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { SkeletonBlock } from "../components/Skeletons";
import { formatIsoDate } from "../domain/format";

interface AboutViewProps {
  version: VersionResponse | null;
}

export function AboutView({ version }: AboutViewProps) {
  const [results, setResults] = useState<ResultsSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiClientError | null>(null);

  const loadSummary = useCallback(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    api
      .getResultsSummary(controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setResults(res);
        setLoading(false);
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) return;
        setError(
          err instanceof ApiClientError
            ? err
            : new ApiClientError({ kind: "network", message: "Unable to load provenance summary." }),
        );
        setLoading(false);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    return loadSummary();
  }, [loadSummary]);

  return (
    <div className="screen-stack">
      <div className="screen-head">
        <div>
          <h1>About CreditWise &amp; Provenance</h1>
          <p className="screen-lead">
            Runtime model metadata, training dataset provenance, documented scope limits, and
            source-controlled evaluation artifacts.
          </p>
        </div>
      </div>

      <div className="contact-grid">
        <section>
          <h2>Developer</h2>
          <p>{contact.developer}</p>
          <a href={`mailto:${contact.email}`}>{contact.email}</a>
          <a href={contact.repository} target="_blank" rel="noopener noreferrer">GitHub repository <i className="go-arrow" aria-hidden="true"></i></a>
        </section>
        <section>
          <h2>Support &amp; queries</h2>
          <p>Ask a question, report a bug or suggest a feature.</p>
          <a href={`mailto:${contact.support}`}>{contact.support}</a>
          <small>Please leave applicant details and financial records out of your email.</small>
        </section>
      </div>

      {error ? (
        <ErrorBanner error={error} title="Provenance summary unavailable" onRetry={loadSummary} />
      ) : null}

      <section className="panel" aria-labelledby="runtime-identity-heading">
        <h2 id="runtime-identity-heading">
          Serving runtime (<code>/version</code>)
        </h2>
        {version ? (
          <dl className="kv-grid">
            <div className="kv-item">
              <dt>Model name</dt>
              <dd>{version.model_name}</dd>
            </div>
            <div className="kv-item">
              <dt>Model version</dt>
              <dd className="measured">{version.model_version}</dd>
            </div>
            <div className="kv-item">
              <dt>Git commit SHA</dt>
              <dd className="measured">{version.git_sha}</dd>
            </div>
            <div className="kv-item">
              <dt>Training timestamp</dt>
              <dd className="measured">{formatIsoDate(version.training_date)}</dd>
            </div>
            <div className="kv-item">
              <dt>Dataset hash</dt>
              <dd className="measured">{version.dataset_hash}</dd>
            </div>
            <div className="kv-item">
              <dt>API version</dt>
              <dd className="measured">{version.api_version}</dd>
            </div>
          </dl>
        ) : (
          <SkeletonBlock variant="panel" lines={3} label="Loading version metadata" />
        )}
      </section>

      <section className="panel" aria-labelledby="data-limits-heading">
        <h2 id="data-limits-heading">Data sources &amp; documented limitations</h2>
        {loading ? (
          <SkeletonBlock variant="panel" lines={3} label="Loading dataset provenance" />
        ) : results ? (
          <p className="muted-text">{results.provenance_note}</p>
        ) : null}

        <ul className="plain-list">
          <li>
            <strong>Primary dataset:</strong> Kaggle <em>Give Me Some Credit</em> (~150,000 raw
            rows; 149,391 deduplicated/cleaned records; target <code>SeriousDlqin2yrs</code> — 2-year
            delinquency indicator).
          </li>
          <li>
            <strong>External generalization benchmark:</strong> UCI Statlog German Credit (1,000 rows,
            wide bootstrap confidence intervals) tested separately through the shared evaluation
            pipeline.
          </li>
          <li>
            <strong>Cost threshold assumptions:</strong> Cost-optimized thresholds ($10,000 loan
            amount, 12% net interest margin, 60% LGD, $150 review cost, 40% capture rate) are
            illustrative academic assumptions, not bank underwriting policy.
          </li>
          <li>
            <strong>Interpretability &amp; fairness limits:</strong> SHAP attributes reflect model
            associations rather than repayment causation; demographic parity vs. equal opportunity
            criteria conflict mathematically under unequal base default rates.
          </li>
        </ul>

        <div className="disclaimer-box" role="note">
          {API_APP_DISCLAIMER}
        </div>
      </section>

      <section className="panel" aria-labelledby="docs-links-heading">
        <h2 id="docs-links-heading">Project &amp; API references</h2>
        <div className="link-grid">
          <a href="/" className="btn btn--secondary">
            Static Evidence Showcase (/)
          </a>
          <a href="/docs" className="btn btn--secondary">
            Swagger OpenAPI (/docs)
          </a>
          <a href="/redoc" className="btn btn--secondary">
            ReDoc Schema (/redoc)
          </a>
          <a
            href="https://github.com/krkreddyspace-ui/CreditWise/blob/main/docs/MODEL_CARD.md"
            target="_blank"
            rel="noreferrer"
            className="btn btn--secondary"
          >
            MODEL_CARD.md
          </a>
          <a
            href="https://github.com/krkreddyspace-ui/CreditWise/blob/main/docs/DATASHEET.md"
            target="_blank"
            rel="noreferrer"
            className="btn btn--secondary"
          >
            DATASHEET.md
          </a>
          <a
            href="https://github.com/krkreddyspace-ui/CreditWise/blob/main/docs/ABLATIONS.md"
            target="_blank"
            rel="noreferrer"
            className="btn btn--secondary"
          >
            ABLATIONS.md
          </a>
        </div>
      </section>
    </div>
  );
}
