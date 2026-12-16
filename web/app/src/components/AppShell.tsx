import type { ReactNode } from "react";
import type { HealthResponse, VersionResponse } from "@shared/types";
import {
  AboutIcon,
  AssessIcon,
  BatchIcon,
  ModelIcon,
  MonitoringIcon,
  WhatIfIcon,
} from "./Icons";

export type ConsoleRouteId =
  | "assess"
  | "what-if"
  | "batch"
  | "model"
  | "monitoring"
  | "about";

interface NavItem {
  id: ConsoleRouteId;
  label: string;
  renderIcon: () => ReactNode;
}

export const CONSOLE_ROUTES: readonly NavItem[] = [
  { id: "assess", label: "Assess", renderIcon: () => <AssessIcon /> },
  { id: "what-if", label: "What-if", renderIcon: () => <WhatIfIcon /> },
  { id: "batch", label: "Batch", renderIcon: () => <BatchIcon /> },
  { id: "model", label: "Model", renderIcon: () => <ModelIcon /> },
  { id: "monitoring", label: "Monitoring", renderIcon: () => <MonitoringIcon /> },
  { id: "about", label: "About", renderIcon: () => <AboutIcon /> },
];

interface AppShellProps {
  activeRoute: ConsoleRouteId;
  onSelectRoute: (route: ConsoleRouteId) => void;
  version: VersionResponse | null;
  health: HealthResponse | null;
  metaLoading: boolean;
  metaError: string | null;
  onRetryMeta: () => void;
  children: ReactNode;
}

export function AppShell({
  activeRoute,
  onSelectRoute,
  version,
  health,
  metaLoading,
  metaError,
  onRetryMeta,
  children,
}: AppShellProps) {
  const isDemoModel = Boolean(version?.is_demo_model || health?.is_demo_model);
  const modelName = version?.model_name ?? health?.model_name ?? null;
  const modelVersion = version?.model_version ?? health?.model_version ?? null;

  return (
    <div className="console-shell">
      <a className="skip-link" href="#console-main">
        Skip to workspace
      </a>

      <header className="console-header">
        <div className="header-inner">
          <div className="header-brand">
            <a className="brand-mark" href="/app">
              CreditWise
            </a>
            {metaLoading ? (
              <span className="chip chip--cool">Loading model metadata…</span>
            ) : modelName ? (
              <span className="chip chip--cool" title="Active runtime artifact from /version">
                {modelName} · <span className="measured">{modelVersion}</span>
              </span>
            ) : (
              <span className="chip chip--bad">API offline</span>
            )}
          </div>

          <div className="header-utility">
            <a href="/" className="utility-link">
              Showcase
            </a>
            <a href="/docs" className="utility-link">
              API docs
            </a>
          </div>
        </div>

        {isDemoModel ? (
          <div className="demo-banner" role="status" aria-live="polite">
            <div className="demo-banner__inner">
              <span>
                <strong>Demo model active:</strong> Predictions are served by the synthetic fallback
                development model, not the real Kaggle-trained champion.
              </span>
            </div>
          </div>
        ) : null}

        {metaError ? (
          <div className="demo-banner demo-banner--error" role="alert">
            <div className="demo-banner__inner">
              <span>{metaError}</span>
              <button type="button" className="btn btn--secondary btn--xs" onClick={onRetryMeta}>
                Reconnect
              </button>
            </div>
          </div>
        ) : null}
      </header>

      <div className="console-workspace">
        <nav className="console-rail" aria-label="Console views">
          <ul className="rail-list">
            {CONSOLE_ROUTES.map((item) => {
              const active = item.id === activeRoute;
              return (
                <li key={item.id} className="rail-item">
                  <button
                    type="button"
                    className={`rail-link ${active ? "rail-link--active" : ""}`}
                    aria-current={active ? "page" : undefined}
                    onClick={() => onSelectRoute(item.id)}
                  >
                    {item.renderIcon()}
                    <span>{item.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        <main id="console-main" className="console-main" tabIndex={-1}>
          {children}
        </main>
      </div>
    </div>
  );
}
