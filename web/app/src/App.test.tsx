import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("CreditWise Console shell", () => {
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
