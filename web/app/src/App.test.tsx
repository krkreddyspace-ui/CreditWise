import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("CreditWise Console shell", () => {
  it("opens the dashboard without scoring a sample portfolio", async () => {
    window.history.replaceState(null, "", "/app");
    const fetchMock = vi.fn<(url: string) => Promise<Response>>().mockImplementation(async () => new Response("{}"));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Credit risk dashboard" })).toBeInTheDocument();
    expect(screen.queryByText(/Applicant explorer|Risk distribution|simulated applicants/i)).toBeNull();
    expect(fetchMock.mock.calls.some(([url]) => url.startsWith("/predict"))).toBe(false);
    expect(screen.getByRole("button", { name: "Batch scoring" })).toBeInTheDocument();
  });

  it("explains the current score in plain language and clears stale results on edit", async () => {
    const responses: Record<string, unknown> = {
      "/health": { status: "healthy", is_demo_model: true },
      "/version": { model_name: "Demo", is_demo_model: true },
      "/examples": { presets: [] },
      "/predict?simulation=true": { probability: 0.1, probability_percentage: 10, risk_category: "Low Risk" },
      "/explain": { top_contributing_factors: [
        { feature: "total_past_due", applicant_value: "N/A", shap_value: 0.8 },
        { feature: "RevolvingUtilizationOfUnsecuredLines", applicant_value: 0.24, shap_value: -0.3 },
        { feature: "log_revolving_utilization", applicant_value: "N/A", shap_value: -0.1 },
      ] },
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
    expect(await screen.findByText(/width 60\.0%/)).toBeInTheDocument();
    expect(screen.getByTestId("assess-prob")).toHaveTextContent("10.00%");
    expect(screen.getByText(/about 10 out of 100 people/)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "What raised the estimate" })).toBeInTheDocument();
    expect(screen.getByText(/total recorded late payments/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "What lowered the estimate" })).toBeInTheDocument();
    expect(screen.getByText(/share of available credit already used/i)).toBeInTheDocument();
    expect(screen.getByText("Download dossier PDF")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/age.*years/i), { target: { value: "53" } });
    expect(sessionStorage.getItem("creditwise.session_profile.v1")).toBeNull();
    expect(screen.queryByTestId("assess-prob")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Your result in plain language" })).toBeNull();
    expect(screen.queryByText("Download dossier PDF")).toBeNull();
    responses["/predict?simulation=true"] = { probability: 0.2, probability_percentage: 20, risk_category: "Low Risk" };
    fireEvent.change(screen.getByLabelText(/age.*years/i), { target: { value: "54" } });
    expect(await screen.findByTestId("assess-prob")).toHaveTextContent("20.00%");
    expect(screen.getByText(/about 20 out of 100 people/)).toBeInTheDocument();
    const predictions = vi.mocked(fetch).mock.calls.filter(([url]) => String(url).startsWith("/predict"));
    expect(predictions).toHaveLength(2);
    expect(predictions[1][0]).toBe("/predict?simulation=true");
    expect(JSON.parse(String(predictions[1][1]?.body)).age).toBe(54);
  });

  it("renders navigation and the demo notice without runtime details in the footer", async () => {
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

    expect(await screen.findByText(/Demo model active:/i)).toBeInTheDocument();
    const footer = screen.getByRole("link", { name: /API docs/i }).closest("footer");
    expect(footer).not.toHaveTextContent(/API online|XGBoost|For educational use only/i);
    expect(screen.getByText(/academic decision-support prototype/i)).toBeInTheDocument();
  });
});
