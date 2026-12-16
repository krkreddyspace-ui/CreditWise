import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("CreditWise Console shell", () => {
  it("opens the sample overview and filters the explorer without logging scores", async () => {
    window.history.replaceState(null, "", "/app");
    const fetchMock = vi.fn(async (url: string) => {
      const predictions = Array.from({ length: 250 }, (_, index) => index === 0
        ? { probability: .8, risk_category: "High Risk" }
        : { probability: .1, risk_category: "Low Risk" });
      return new Response(JSON.stringify(url.startsWith("/predict/batch") ? { predictions } : {}));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    expect(screen.getByRole("heading", { name: "Portfolio overview" })).toBeInTheDocument();
    const chart = await screen.findByRole("slider");
    expect(fetchMock.mock.calls.some(([url]) => url === "/predict/batch?simulation=true")).toBe(true);
    fireEvent.keyDown(chart, { key: "End" });
    expect(chart).toHaveAttribute("aria-valuenow", "9");
    fireEvent.click(screen.getByRole("button", { name: /High Risk/ }));
    expect(screen.getByText("CW-001")).toBeInTheDocument();
    expect(screen.queryByText("CW-002")).toBeNull();
  });

  it("shows the clipped width and clears the score and dossier on edit", async () => {
    const responses: Record<string, unknown> = {
      "/health": { status: "healthy", is_demo_model: true },
      "/version": { model_name: "Demo", is_demo_model: true },
      "/examples": { presets: [] },
      "/predict": { probability: 0.1, probability_percentage: 10, risk_category: "Low Risk" },
      "/conformal": {
        lower_bound: 0, upper_bound: 0.6, lower_bound_pct: 0, upper_bound_pct: 60,
        interval_width: 0.6, margin_of_error: 0.5, confidence_percentage: 95,
      },
    };
    vi.stubGlobal("fetch", vi.fn(async (url: string) =>
      new Response(JSON.stringify(responses[url] ?? {}), { status: url in responses ? 200 : 404 }),
    ));
    window.history.replaceState(null, "", "#/assess");
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Run risk assessment/i }));
    expect(await screen.findByText(/width 60\.0%/)).toBeInTheDocument();
    expect(screen.getByTestId("assess-prob")).toHaveTextContent("10.00%");
    expect(screen.getByText("Download dossier PDF")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/age.*years/i), { target: { value: "53" } });
    expect(sessionStorage.getItem("creditwise.session_profile.v1")).toBeNull();
    expect(screen.queryByTestId("assess-prob")).toBeNull();
    expect(screen.queryByText("Download dossier PDF")).toBeNull();
  });

  it("renders navigation rail, runtime version pill, demo notice, and Assess view", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              status: "healthy",
              environment: "development",
              model_name: "XGBoost (Unweighted)",
              model_version: "1.0.0",
              is_synthetic_demo: true,
              is_demo_model: true,
              features_count: 17,
              pipeline_ready: true,
            }),
          });
        }
        if (url.endsWith("/version")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              api_version: "1.0.0",
              model_name: "XGBoost (Unweighted)",
              model_version: "1.0.0",
              is_demo_model: true,
              git_sha: "5965fea",
              training_date: "2026-12-16",
              dataset_hash: "abc123",
              metrics: [],
            }),
          });
        }
        if (url.endsWith("/examples")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              is_illustrative: true,
              source_note: "Illustrative input presets.",
              presets: [],
            }),
          });
        }
        if (url.endsWith("/decision/thresholds")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              active_risk_thresholds: { low_max: 0.3, medium_max: 0.6 },
              active_policy_note: "Low < 0.30",
              bands: [],
              cost_assumptions: {},
              cost_comparison_available: false,
              cost_comparison: [],
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
      }),
    );

    window.history.replaceState(null, "", "#/assess");
    render(<App />);

    expect(
      screen.getByRole("heading", { name: /Applicant Risk Assessment/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: /Console views/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Assess$/i })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("button", { name: /^What-if$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Batch$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Model$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Monitoring$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^About$/i })).toBeInTheDocument();

    expect(await screen.findByText(/XGBoost \(Unweighted\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Demo model active:/i)).toBeInTheDocument();
    expect(screen.getByText(/academic decision-support prototype/i)).toBeInTheDocument();
  });
});
