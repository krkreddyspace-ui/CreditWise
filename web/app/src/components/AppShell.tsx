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
  | "overview"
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
  { id: "overview", label: "Overview", renderIcon: () => (
    <svg width="16" height="16" viewBox="0 0 16 16" stroke="currentColor" strokeWidth="1.4" fill="none" aria-hidden="true">
      {[1.5,9].flatMap(x => [1.5,9].map(y => <rect key={x+"-"+y} x={x} y={y} width="5.5" height="5.5" rx="1.2" />))}
    </svg>
  ) },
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
    <div className="console-workspace">
      <a className="skip-link" href="#console-main" onClick={event => {
        event.preventDefault();
        document.getElementById("console-main")?.focus();
      }}>Skip to workspace</a>
      <aside className="console-rail">
        <a href="#/overview" className="brand-mark">CreditWise</a>
        <nav aria-label="Console views">
          <select aria-label="Switch view" value={activeRoute}
            onChange={event => onSelectRoute(event.target.value as ConsoleRouteId)}>
            {CONSOLE_ROUTES.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
          {CONSOLE_ROUTES.map(item => (
            <div key={item.id}>
              {item.id === "overview" && <div className="rail-caption">Workspace</div>}
              {item.id === "model" && <div className="rail-caption">Insights</div>}
              <button className="rail-link" aria-current={activeRoute === item.id ? "page" : undefined}
                onClick={() => onSelectRoute(item.id)}>
                {item.renderIcon()}{item.label}
              </button>
            </div>
          ))}
        </nav>
        <div className="runtime">
          <div><i className={health?.status === "healthy" ? "online" : ""} />{metaLoading ? "Connecting…" : health?.status === "healthy" ? "API online" : "Check API"}</div>
          {modelName} {modelVersion && "· v" + modelVersion}
        </div>
      </aside>
      <div className="studio">
        <header className="studio-bar">
          <span className="crumb">Workspace <span> / </span>{CONSOLE_ROUTES.find(r => r.id === activeRoute)?.label}</span>
          {isDemoModel && <span role="status" className="demo-status">Demo model active: synthetic data</span>}
          <a href="/">Showcase</a>
          <a href="/docs">API docs</a>
        </header>
        {metaError && <div className="studio-error" role="alert">
          {metaError} <button className="btn btn--secondary" onClick={onRetryMeta}>Reconnect</button>
        </div>}
        <main className="console-main" id="console-main" key={activeRoute} tabIndex={-1}>
          {children}
          {activeRoute === "overview" && <footer>Simulated profiles are excluded from monitoring. For educational use only.</footer>}
        </main>
      </div>
    </div>
  );
}
