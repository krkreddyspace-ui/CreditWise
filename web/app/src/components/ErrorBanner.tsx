import { ApiClientError } from "../api/client";

interface ErrorBannerProps {
  error: ApiClientError | string | null;
  retryAfterSeconds?: number;
  onRetry?: () => void;
  title?: string;
}

export function ErrorBanner({
  error,
  retryAfterSeconds = 0,
  onRetry,
  title = "Request could not be completed",
}: ErrorBannerProps) {
  if (!error) {
    return null;
  }

  const isRateLimit =
    error instanceof ApiClientError && error.kind === "rate_limit";
  const countdown = retryAfterSeconds > 0
    ? retryAfterSeconds
    : error instanceof ApiClientError
      ? (error.retryAfterSeconds ?? 0)
      : 0;

  const message =
    typeof error === "string"
      ? error
      : isRateLimit && countdown > 0
        ? `Per-IP rate limit reached. You can retry automatically in ${countdown}s.`
        : error.message;

  return (
    <div className="notice notice--bad error-banner" role="alert" aria-live="assertive">
      <div className="error-banner__body">
        <strong className="error-banner__title">
          {isRateLimit ? "Rate limit active (HTTP 429)" : title}
        </strong>
        <p className="error-banner__msg">{message}</p>
      </div>
      {onRetry ? (
        <button
          type="button"
          className="btn btn--secondary btn--sm"
          onClick={onRetry}
          disabled={isRateLimit && countdown > 0}
        >
          {isRateLimit && countdown > 0 ? `Retry (${countdown}s)` : "Retry"}
        </button>
      ) : null}
    </div>
  );
}
