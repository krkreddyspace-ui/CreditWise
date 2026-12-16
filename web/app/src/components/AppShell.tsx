import contact from "@shared/contact.json";
import { useLayoutEffect, useRef, type ReactNode } from "react";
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
  metaError: string | null;
  onRetryMeta: () => void;
  children: ReactNode;
}

export function AppShell({
  activeRoute,
  onSelectRoute,
  version,
  health,
  metaError,
  onRetryMeta,
  children,
}: AppShellProps) {
  const isDemoModel = Boolean(version?.is_demo_model || health?.is_demo_model);

  const nav = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const menu = nav.current;
    const current = menu?.querySelector<HTMLElement>("[aria-current]");
    if (!menu || !current) return;
    const move = () => {
      menu.style.setProperty("--pill-x", current.offsetLeft + "px");
      menu.style.setProperty("--pill-w", current.offsetWidth + "px");
    };
    move();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(move);
    observer.observe(menu);
    observer.observe(current);
    return () => observer.disconnect();
  }, [activeRoute]);

  return (
    <div className="console-workspace">
      <a className="skip-link" href="#console-main" onClick={event => {
        event.preventDefault();
        document.getElementById("console-main")?.focus();
      }}>Skip to workspace</a>
      <header className="console-rail">
        <a href="#/overview" className="brand-mark">CreditWise</a>
        <nav ref={nav} aria-label="Console views">
          <select aria-label="Switch view" value={activeRoute}
            onChange={event => onSelectRoute(event.target.value as ConsoleRouteId)}>
            {CONSOLE_ROUTES.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
          {CONSOLE_ROUTES.map(item => (
            <button key={item.id} className="rail-link" aria-current={activeRoute === item.id ? "page" : undefined}
              onClick={() => onSelectRoute(item.id)}>
              {item.renderIcon()}{item.label}
            </button>
          ))}
        </nav>
        <div className="header-tools">
          <a href="/">Showcase <i className="go-arrow" aria-hidden="true" /></a>
          <button className="theme-switch" aria-label="Switch between light and dark mode">
            <span className="to-light">☀ Light</span><span className="to-dark">☾ Dark</span>
          </button>
        </div>
      </header>
      <div className="studio">
        {isDemoModel && <div role="status" className="demo-status">Demo model active: synthetic data</div>}
        {metaError && <div className="studio-error" role="alert">
          {metaError} <button className="btn btn--secondary" onClick={onRetryMeta}>Reconnect</button>
        </div>}
        <main className="console-main" id="console-main" key={activeRoute} tabIndex={-1}>
          {children}
          <footer className="runtime">
            <a href="#/about">Developer</a>
            <a href={`mailto:${contact.support}`}>Support &amp; queries</a>
            <a href={contact.repository} target="_blank" rel="noopener noreferrer">GitHub <i className="go-arrow" aria-hidden="true" /></a>
            <a href="/" className="small-showcase">Showcase</a>
            <a href="/docs">API docs <i className="go-arrow" aria-hidden="true" /></a>
          </footer>
        </main>
      </div>
    </div>
  );
}
