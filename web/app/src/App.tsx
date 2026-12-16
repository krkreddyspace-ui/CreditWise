import { Overview } from "./views/Overview";
import { useCallback, useEffect, useState } from "react";
import type { HealthResponse, VersionResponse } from "@shared/types";
import { api, ApiClientError, isAbortError } from "./api/client";
import { AppShell, CONSOLE_ROUTES, type ConsoleRouteId } from "./components/AppShell";
import { useSessionProfile } from "./hooks/useSessionProfile";
import { AboutView } from "./views/AboutView";
import { AssessView } from "./views/AssessView";
import { BatchView } from "./views/BatchView";
import { ModelView } from "./views/ModelView";
import { MonitoringView } from "./views/MonitoringView";
import { WhatIfView } from "./views/WhatIfView";

const VALID_ROUTE_IDS = new Set<string>(CONSOLE_ROUTES.map((r) => r.id));

function readRouteFromHash(): ConsoleRouteId {
  try {
    const raw = window.location.hash.replace(/^#\/?/, "").trim();
    if (VALID_ROUTE_IDS.has(raw)) {
      return raw as ConsoleRouteId;
    }
  } catch {
    // Ignore restricted location environments
  }
  return "overview";
}

export function App() {
  const [route, setRoute] = useState<ConsoleRouteId>(readRouteFromHash);
  const [version, setVersion] = useState<VersionResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [metaError, setMetaError] = useState<string | null>(null);

  const { draft, setDraft, loadProfile } = useSessionProfile();

  const navigate = useCallback((nextRoute: ConsoleRouteId) => {
    setRoute(nextRoute);
    try {
      const targetHash = `#/${nextRoute}`;
      if (window.location.hash !== targetHash) {
        window.location.hash = targetHash;
      }
    } catch {
      // Ignore hash assignment issues
    }
  }, []);

  useEffect(() => {
    const activeItem = CONSOLE_ROUTES.find((r) => r.id === route);
    if (activeItem) {
      document.documentElement.scrollTop = 0;
      document.title = `${activeItem.label} — CreditWise Console`;
    }
  }, [route]);

  useEffect(() => {
    const onHashChange = () => {
      setRoute(readRouteFromHash());
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const loadRuntimeMetadata = useCallback(() => {
    const controller = new AbortController();
    setMetaLoading(true);
    setMetaError(null);

    Promise.allSettled([
      api.getHealth(controller.signal),
      api.getVersion(controller.signal),
    ]).then(([healthRes, versionRes]) => {
      if (controller.signal.aborted) return;

      if (healthRes.status === "fulfilled") {
        setHealth(healthRes.value);
      }
      if (versionRes.status === "fulfilled") {
        setVersion(versionRes.value);
      }

      if (healthRes.status === "rejected" && versionRes.status === "rejected") {
        const err = versionRes.reason ?? healthRes.reason;
        if (!isAbortError(err)) {
          setMetaError(
            err instanceof ApiClientError
              ? err.message
              : "Unable to connect to the FastAPI runtime.",
          );
        }
      }
      setMetaLoading(false);
    });

    return () => controller.abort();
  }, []);

  useEffect(() => {
    return loadRuntimeMetadata();
  }, [loadRuntimeMetadata]);

  return (
    <AppShell
      activeRoute={route}
      onSelectRoute={navigate}
      version={version}
      health={health}
      metaLoading={metaLoading}
      metaError={metaError}
      onRetryMeta={loadRuntimeMetadata}
    >
      {route === "overview" ? (
        <Overview onAssess={(profile) => {
          if (profile) loadProfile(profile);
          navigate("assess");
        }} />
      ) : route === "assess" ? (
        <AssessView
          draft={draft}
          onDraftChange={setDraft}
          onLoadProfile={loadProfile}
        />
      ) : route === "what-if" ? (
        <WhatIfView draft={draft} onDraftChange={setDraft} />
      ) : route === "batch" ? (
        <BatchView />
      ) : route === "model" ? (
        <ModelView />
      ) : route === "monitoring" ? (
        <MonitoringView onNavigate={navigate} />
      ) : (
        <AboutView version={version} />
      )}
    </AppShell>
  );
}
