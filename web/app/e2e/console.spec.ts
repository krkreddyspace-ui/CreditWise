import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { expect, test } from "@playwright/test";

const REPO_ROOT = process.cwd();
const ASSETS_DIR = path.join(REPO_ROOT, "docs", "assets");
const E2E_PORT = 18942;
const BASE_URL = `http://127.0.0.1:${E2E_PORT}`;

async function waitForHealth(
  url: string,
  proc: ChildProcess,
  getStderr: () => string,
  timeoutMs = 90_000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`uvicorn exited early (${proc.exitCode}): ${getStderr()}`);
    }
    try {
      const res = await fetch(`${url}/health`);
      if (res.ok) {
        return;
      }
    } catch {
      // Server still booting
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`Timed out waiting for FastAPI health check at ${url}. stderr: ${getStderr()}`);
}

function stopProcessTree(proc: ChildProcess | null): void {
  if (!proc || proc.pid === undefined) return;
  if (process.platform === "win32") {
    spawnSync("taskkill", ["/F", "/T", "/PID", String(proc.pid)], { stdio: "ignore" });
  } else {
    proc.kill("SIGKILL");
  }
}

test.describe.serial("CreditWise Console E2E (synthetic fallback uvicorn)", () => {
  let tmpRoot = "";
  let modelsDir = "";
  let monitoringDb = "";
  let serverProc: ChildProcess | null = null;

  test.beforeAll(async () => {
    test.setTimeout(180_000);
    fs.mkdirSync(ASSETS_DIR, { recursive: true });
    tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "creditwise-e2e-"));
    modelsDir = path.join(tmpRoot, "models");
    monitoringDb = path.join(tmpRoot, "monitoring.db");

    const seed = spawnSync(
      "python",
      [
        "-c",
        `from pathlib import Path; from src.bootstrap import train_synthetic_fallback; train_synthetic_fallback(Path(r"${modelsDir}"), n_rows=800)`,
      ],
      { cwd: REPO_ROOT, encoding: "utf8", timeout: 120_000 },
    );
    if (seed.status !== 0) {
      throw new Error(`Synthetic fallback seeding failed: ${seed.stderr || seed.stdout}`);
    }

    let stderrBuf = "";
    serverProc = spawn(
      "python",
      ["-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", String(E2E_PORT)],
      {
        cwd: REPO_ROOT,
        env: {
          ...process.env,
          CREDITWISE_ENV: "development",
          CREDITWISE_MODELS_DIR: modelsDir,
          CREDITWISE_MONITORING_DB: monitoringDb,
        },
        stdio: ["ignore", "ignore", "pipe"],
      },
    );
    serverProc.stderr?.on("data", (chunk) => {
      stderrBuf += String(chunk);
    });

    await waitForHealth(BASE_URL, serverProc, () => stderrBuf, 90_000);
  });

  test.afterAll(() => {
    stopProcessTree(serverProc);
    serverProc = null;
    if (tmpRoot && fs.existsSync(tmpRoot)) {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  test("theme preference follows the user across the showcase and console", async ({ page }) => {
    await page.goto(BASE_URL + "/");
    await page.locator(".theme-switch").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    await page.goto(BASE_URL + "/app");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    await page.locator(".theme-switch").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  });

  test("Assess, What-if, Model, Monitoring, About, keyboard nav, 360px layout, and assets screenshots", async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on("pageerror", (err) => pageErrors.push(err.message));

    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto(`${BASE_URL}/app`, { waitUntil: "networkidle" });

    await expect(page.getByRole("heading", { name: "Credit risk dashboard" })).toBeVisible();
    await page.getByRole("button", { name: "New assessment" }).click();
    // Demo model notice must be visible
    await expect(page.getByText(/Demo model active:/i)).toBeVisible();
    await expect(page.getByRole("heading", { name: /Applicant Risk Assessment/i })).toBeVisible();

    // Load illustrative preset & run parallel assessment
    const presetBtn = page.getByRole("button", { name: /Severe utilization/i });
    await expect(presetBtn).toBeVisible();
    await presetBtn.click();

    // Wait for prediction probability, conformal interval, decision ruler, SHAP, narrative, and recourse
    await expect(page.getByTestId("assess-prob")).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText(/Split-conformal interval/i)).toBeVisible();
    await expect(page.getByText(/Decision threshold ruler/i)).toBeVisible();
    await expect(page.getByRole("list", { name: /Top local SHAP/i })).toBeVisible({
      timeout: 20_000,
    });
    await expect(page.getByText(/Underwriting context:/i)).toBeVisible({ timeout: 20_000 });
    await expect(
      page.getByText(/Feasible recourse found|Target not reached|Already within target/i),
    ).toBeVisible({ timeout: 20_000 });

    // Verify PDF download endpoint responds with a valid PDF download
    const pdfPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: /Download dossier PDF/i }).click();
    const pdfDownload = await pdfPromise;
    expect(pdfDownload.suggestedFilename()).toBe("CreditWise_Audit_Dossier.pdf");

    await page.screenshot({ path: path.join(ASSETS_DIR, "web_assess.png"), fullPage: true });

    // Navigate via keyboard (focus button + Enter) to What-if
    const whatIfNav = page.getByRole("button", { name: /^What-if$/i });
    await whatIfNav.focus();
    await page.keyboard.press("Enter");

    await expect(page.getByRole("heading", { name: /What-If Scenario Simulator/i })).toBeVisible();
    await expect(page.getByTestId("whatif-baseline-prob")).toBeVisible({ timeout: 15_000 });
    const baseText = await page.getByTestId("whatif-baseline-prob").textContent();

    // Adjust utilization and 90+ late downward via numeric steppers
    const utilInput = page.getByLabel(/Revolving utilization numeric value/i);
    await utilInput.fill("0.10");
    const late90Input = page.getByLabel(/90\+ days late numeric value/i);
    await late90Input.fill("0");
    await expect(page.getByText(/Changed attributes/i)).toBeVisible();
    await page.waitForTimeout(450);
    await expect(page.getByTestId("whatif-modified-prob")).toBeVisible();
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_whatif.png"), fullPage: true });

    // Reset back to baseline
    await page.getByRole("button", { name: /Reset to baseline/i }).click();
    await page.waitForTimeout(350);
    await expect(page.getByTestId("whatif-modified-prob")).toHaveText(baseText ?? "");

    // Model view + tabs
    await page.getByRole("button", { name: /^Model$/i }).click();
    await expect(page.getByRole("heading", { name: /Model Intelligence/i })).toBeVisible();
    await expect(page.getByRole("table").first()).toBeVisible({ timeout: 15_000 });
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_model.png"), fullPage: true });

    await page.getByRole("tab", { name: /Fairness & Age Ablation/i }).click();
    await expect(page.getByText(/ThresholdOptimizer|disparities/i).first()).toBeVisible();

    // Monitoring view (should show logged predictions from Assess + What-if, or honest state)
    await page.getByRole("button", { name: /^Monitoring$/i }).click();
    await expect(page.getByRole("heading", { name: /Drift & PSI Monitoring/i })).toBeVisible();
    await expect(page.getByText(/Logged predictions/i)).toBeVisible();
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_monitoring.png"), fullPage: true });

    // About view
    await page.getByRole("button", { name: /^About$/i }).click();
    await expect(page.getByRole("heading", { name: /About CreditWise/i })).toBeVisible();
    await expect(page.getByText(/Give Me Some Credit/i).first()).toBeVisible();
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_about.png"), fullPage: true });

    // 360px mobile overflow check on Assess
    await page.getByRole("button", { name: /^Assess$/i }).click();
    await page.setViewportSize({ width: 360, height: 800 });
    await page.waitForTimeout(150);
    const mobileOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(mobileOverflow).toBe(false);
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_mobile_360.png"), fullPage: false });

    expect(pageErrors).toEqual([]);
  });

  test("Batch handles invalid CSV row errors and valid CSV scoring + export", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto(`${BASE_URL}/app#/batch`, { waitUntil: "networkidle" });
    await expect(page.getByRole("heading", { name: /Portfolio Batch Scoring/i })).toBeVisible();

    // 1. Invalid CSV upload (age < 18)
    const invalidCsv = [
      "RevolvingUtilizationOfUnsecuredLines,age,NumberOfTime30-59DaysPastDueNotWorse,DebtRatio,MonthlyIncome,NumberOfOpenCreditLinesAndLoans,NumberOfTimes90DaysLate,NumberRealEstateLoansOrLines,NumberOfTime60-89DaysPastDueNotWorse,NumberOfDependents",
      "0.25,14,0,0.3,5000,5,0,1,0,1",
    ].join("\n");

    const fileInput = page.locator("#batch-csv-input");
    await fileInput.setInputFiles({
      name: "invalid_batch.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(invalidCsv, "utf8"),
    });

    await expect(page.getByText(/Row validation issues \(1 error found\)/i)).toBeVisible();
    await expect(page.getByText(/Must be at least 18/i)).toBeVisible();

    // 2. Valid CSV upload
    const validCsv = [
      "RevolvingUtilizationOfUnsecuredLines,age,NumberOfTime30-59DaysPastDueNotWorse,DebtRatio,MonthlyIncome,NumberOfOpenCreditLinesAndLoans,NumberOfTimes90DaysLate,NumberRealEstateLoansOrLines,NumberOfTime60-89DaysPastDueNotWorse,NumberOfDependents",
      "0.12,45,0,0.22,7200,8,0,1,0,1",
      "0.89,31,2,0.74,3100,6,1,0,1,2",
    ].join("\n");

    await fileInput.setInputFiles({
      name: "valid_batch.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(validCsv, "utf8"),
    });

    await expect(page.getByText(/Scored rows/i)).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("button", { name: /Export results CSV/i })).toBeVisible();

    // 3. One-click Preloaded Illustrative Portfolio (250 rows)
    await page
      .locator(".head-actions")
      .getByRole("button", { name: /Load preloaded portfolio \(250 rows\)/i })
      .click();
    await expect(page.getByText(/Page 1 of 5/i)).toBeVisible({ timeout: 20_000 });
    await page.getByRole("button", { name: "Next", exact: true }).click();
    const row = page.getByRole("row").filter({ has: page.getByRole("button", { name: "View details for row 51", exact: true }) });
    const score = await row.getByRole("cell").nth(1).innerText();
    const age = await row.getByRole("cell").last().innerText();
    await row.getByRole("cell").nth(1).click();
    const details = page.getByRole("dialog", { name: /Row 51/ });
    await expect(details.locator("#field-age")).toHaveValue(age);
    await expect(details.getByTestId("assess-prob")).toHaveText(score);
    await expect(details.getByText(/Underwriting context:/i)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(details).toHaveCount(0);
    await expect(page.getByText(/Page 2 of 5/i)).toBeVisible();
    await page.getByRole("button", { name: "Previous", exact: true }).click();
    await page.screenshot({ path: path.join(ASSETS_DIR, "web_batch.png"), fullPage: true });
  });

  test("Recovers cleanly without crashing when FastAPI stops mid-session", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto(`${BASE_URL}/app#/assess`, { waitUntil: "networkidle" });
    await expect(page.getByRole("heading", { name: /Applicant Risk Assessment/i })).toBeVisible();

    // Stop uvicorn mid-test
    stopProcessTree(serverProc);
    serverProc = null;

    await page.locator("#field-age").fill("57");
    await expect(page.getByRole("alert").first()).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText(/Unable to reach the FastAPI server/i).first()).toBeVisible();
  });
});
