/**
 * Build-time renderer for CreditWise static showcase (`web/site/index.html`).
 * Reads verified figures from `web/shared/results.json` so zero numbers are
 * hardcoded in HTML and zero client-side JavaScript is required to display data.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../..");
const resultsPath = path.join(repoRoot, "web/shared/results.json");
const templatePath = path.join(here, "template.html");
const outPath = path.join(here, "index.html");
const docsAssetsDir = path.join(repoRoot, "docs", "assets");
const siteAssetsDir = path.join(here, "assets");

const workbenchImages = [
  "web_assess.png",
  "web_whatif.png",
  "web_batch.png",
  "web_model.png",
];
fs.mkdirSync(siteAssetsDir, { recursive: true });
for (const img of workbenchImages) {
  const srcImg = path.join(docsAssetsDir, img);
  const dstImg = path.join(siteAssetsDir, img);
  if (fs.existsSync(srcImg)) {
    fs.copyFileSync(srcImg, dstImg);
  }
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmt(num, digits = 4) {
  if (typeof num !== "number" || Number.isNaN(num)) return "Unavailable";
  return num.toFixed(digits);
}

function fmtPct(num, digits = 2) {
  if (typeof num !== "number" || Number.isNaN(num)) return "Unavailable";
  return `${(num * 100).toFixed(digits)}%`;
}

function fmtInt(num) {
  if (typeof num !== "number" || Number.isNaN(num)) return "Unavailable";
  return Math.round(num).toLocaleString("en-US");
}

const results = JSON.parse(fs.readFileSync(resultsPath, "utf8"));
const blocks = results.blocks ?? {};
const champion = blocks.champion;
const dataset = blocks.dataset;
const modelComp = blocks.model_comparison?.rows ?? [];
const calSummary = blocks.calibration?.summary;
const calComp = blocks.calibration?.comparison ?? [];
const conformal = blocks.conformal;
const shapTop = (blocks.shap_importance?.rows ?? []).slice(0, 5);
const costRows = blocks.cost_thresholds?.rows ?? [];
const imbalanceRows = blocks.imbalance_comparison?.rows ?? [];
const ageAblationRows = blocks.age_ablation?.rows ?? [];
const fairnessMitigation = blocks.fairness?.mitigation_before_after ?? [];
const loadEndpoints = blocks.load_test?.endpoints ?? [];
const germanComp = blocks.german_credit?.comparison ?? [];
const germanFair = blocks.german_credit?.fairness ?? [];
const missingList = results.missing ?? [];

if (!champion) {
  throw new Error("web/shared/results.json is missing required 'blocks.champion'. Run `python -m src.export_ui_data` first.");
}

// 1. Hero numbers
const heroAuc = fmt(champion.roc_auc, 4);
const heroCi = Array.isArray(champion.roc_auc_ci)
  ? `[${fmt(champion.roc_auc_ci[0], 4)}, ${fmt(champion.roc_auc_ci[1], 4)}]`
  : "CI unavailable";
const heroCv =
  champion.cv_roc_auc_mean != null && champion.cv_roc_auc_std != null
    ? `${fmt(champion.cv_roc_auc_mean, 4)} ± ${fmt(champion.cv_roc_auc_std, 4)}`
    : "Unavailable";

// 2. Stage 1.0: Model comparison CV + test table (5 rows)
const modelRowsHtml = modelComp
  .map((row) => {
    const isChamp = row.Model === champion.model_name;
    return `<tr${isChamp ? ' class="is-champion"' : ""}>
      <th scope="row">${escapeHtml(row.Model)}</th>
      <td class="measured">${escapeHtml(row["CV ROC-AUC"])}</td>
      <td class="measured">${fmt(row["ROC-AUC"], 4)}</td>
      <td class="measured">${fmt(row.KS, 4)}</td>
      <td class="measured">${fmt(row["Brier Score"], 4)}</td>
    </tr>`;
  })
  .join("\n");

// 3. Stage 2.0: Calibration & Conformal comparison rows
const weightedXgbCal = calComp.find((r) => r.Model === "XGBoost");
const unweightedXgbCal = calComp.find((r) => r.Model === "XGBoost (Unweighted)");
const conformal90 = conformal?.coverage?.["90"];
const conformal95 = conformal?.coverage?.["95"];

const calComparisonHtml =
  weightedXgbCal && unweightedXgbCal
    ? `<div class="diff-grid">
        <div class="diff-cell diff-cell--minus">
          <span class="diff-sign" aria-hidden="true">−</span>
          <span class="diff-name">XGBoost weighted (raw)</span>
          <span class="measured">${fmt(weightedXgbCal.Brier_Raw, 4)} Brier</span>
        </div>
        <div class="diff-cell diff-cell--plus">
          <span class="diff-sign" aria-hidden="true">+</span>
          <span class="diff-name">XGBoost weighted (isotonic)</span>
          <span class="measured">${fmt(weightedXgbCal.Brier_Isotonic, 4)} Brier</span>
        </div>
        <div class="diff-cell">
          <span class="diff-sign" aria-hidden="true">=</span>
          <span class="diff-name">${escapeHtml(champion.model_name)} (raw retained)</span>
          <span class="measured">${fmt(unweightedXgbCal.Brier_Raw, 4)} Brier</span>
        </div>
        <div class="diff-cell">
          <span class="diff-sign" aria-hidden="true">=</span>
          <span class="diff-name">90% / 95% conformal coverage</span>
          <span class="measured">${fmtPct(conformal90?.empirical_coverage, 2)} / ${fmtPct(conformal95?.empirical_coverage, 2)}</span>
        </div>
      </div>`
    : `<p class="empty-note">Calibration comparison missing from results.json.</p>`;

// 4. Stage 3.0: SHAP global importance bars
const maxShap = shapTop.reduce((acc, r) => Math.max(acc, Number(r.mean_abs_shap) || 0), 0) || 1;
const shapBarsHtml = shapTop
  .map((row) => {
    const val = Number(row.mean_abs_shap) || 0;
    const widthPct = Math.max(4, Math.round((val / maxShap) * 100));
    return `<li class="bar-row">
      <div class="bar-meta">
        <span class="bar-feature">${escapeHtml(row.feature)}</span>
        <span class="measured">${fmt(val, 4)}</span>
      </div>
      <div class="bar-track" aria-hidden="true">
        <span class="bar-fill" style="--bar-w: ${widthPct}%"></span>
      </div>
    </li>`;
  })
  .join("\n");

// 5. Stage 4.0: Decision ruler (active thresholds vs cost-optimized X_cal thresholds)
const baselinePolicy = costRows.find((r) => String(r.Policy).startsWith("Baseline"));
const costPolicy = costRows.find((r) => String(r.Policy).startsWith("Cost-Optimized"));
const rulerHtml =
  baselinePolicy && costPolicy
    ? `<div class="ruler-block">
        <div class="ruler-row">
          <div class="ruler-head">
            <span>Active API thresholds (/predict)</span>
            <span class="measured">Approve &lt; ${fmt(baselinePolicy.t_approve, 2)}, Decline &ge; ${fmt(baselinePolicy.t_decline, 2)}</span>
          </div>
          <div class="ruler-track" aria-hidden="true">
            <span class="ruler-seg ruler-seg--ok" style="--seg-w: ${Math.round(baselinePolicy.approve_rate * 100)}%"></span>
            <span class="ruler-seg ruler-seg--review" style="--seg-w: ${Math.round(baselinePolicy.review_rate * 100)}%"></span>
            <span class="ruler-seg ruler-seg--bad" style="--seg-w: ${Math.max(2, Math.round(baselinePolicy.decline_rate * 100))}%"></span>
          </div>
          <p class="ruler-caption">Approved <span class="measured">${fmtPct(baselinePolicy.approve_rate, 2)}</span>, default rate <span class="measured">${fmtPct(baselinePolicy.approved_default_rate, 2)}</span>, profit <span class="measured">$${baselinePolicy.expected_profit_per_applicant.toFixed(2)}</span></p>
        </div>
        <div class="ruler-row">
          <div class="ruler-head">
            <span>Cost-optimized (calibration split)</span>
            <span class="measured">Approve &lt; ${fmt(costPolicy.t_approve, 2)}, Decline &ge; ${fmt(costPolicy.t_decline, 2)}</span>
          </div>
          <div class="ruler-track" aria-hidden="true">
            <span class="ruler-seg ruler-seg--ok" style="--seg-w: ${Math.round(costPolicy.approve_rate * 100)}%"></span>
            <span class="ruler-seg ruler-seg--review" style="--seg-w: ${Math.round(costPolicy.review_rate * 100)}%"></span>
            <span class="ruler-seg ruler-seg--bad" style="--seg-w: ${Math.round(costPolicy.decline_rate * 100)}%"></span>
          </div>
          <p class="ruler-caption">Approved <span class="measured">${fmtPct(costPolicy.approve_rate, 2)}</span>, default rate <span class="measured">${fmtPct(costPolicy.approved_default_rate, 2)}</span>, profit <span class="measured">$${costPolicy.expected_profit_per_applicant.toFixed(2)}</span></p>
        </div>
      </div>`
    : `<p class="empty-note">Decision threshold comparison missing from results.json.</p>`;

// 6. Stage 5.0: PSI monitoring & load strip
const predictLoad = loadEndpoints.find((e) => e.endpoint === "POST /predict");
const missingDrift = missingList.find((m) => m.key === "drift_simulation");
const psiStripHtml = `<dl class="strip-grid">
  <div class="strip-cell">
    <dt>PSI warning threshold</dt>
    <dd class="measured">&ge; 0.10</dd>
  </div>
  <div class="strip-cell">
    <dt>PSI alert threshold</dt>
    <dd class="measured">&ge; 0.25</dd>
  </div>
  <div class="strip-cell">
    <dt>POST /predict p50 / p95</dt>
    <dd class="measured">${predictLoad ? `${Math.round(predictLoad.p50_ms)} ms / ${Math.round(predictLoad.p95_ms)} ms` : "Unavailable"}</dd>
  </div>
  <div class="strip-cell">
    <dt>Offline drift export</dt>
    <dd class="fact-name">${missingDrift ? "Not saved to disk" : "Present"}</dd>
  </div>
</dl>`;

// 7. Honest evidence comparisons
const smoteRow = imbalanceRows.find((r) => r.strategy === "smote");
const noneRow = imbalanceRows.find((r) => r.strategy === "none");
const withAgeRow = ageAblationRows.find((r) => String(r.Variant).startsWith("With Age"));
const withoutAgeRow = ageAblationRows.find((r) => String(r.Variant).startsWith("Without Age"));
const beforeMit = fairnessMitigation.find((r) => r.Stage === "Before Mitigation");
const afterMit = fairnessMitigation.find((r) => r.Stage === "After ThresholdOptimizer");
const gcWinner = germanComp.find((r) => r.Model === "Logistic Regression");
const gcAgeFair = germanFair.find((r) => r.attribute === "age");

const template = fs.readFileSync(templatePath, "utf8");
const canonicalUrl = process.env.CREDITWISE_PUBLIC_URL || "https://creditwise-api.onrender.com/";
const canonicalOrigin = canonicalUrl.replace(/\/+$/, "");

const contact = JSON.parse(fs.readFileSync(path.join(repoRoot, "web/shared/contact.json"), "utf8"));
const replacements = {
  "{{DEVELOPER}}": escapeHtml(contact.developer),
  "{{DEVELOPER_EMAIL}}": escapeHtml(contact.email),
  "{{SUPPORT_EMAIL}}": escapeHtml(contact.support),
  "{{REPOSITORY}}": escapeHtml(contact.repository),
  "{{CANONICAL_URL}}": escapeHtml(canonicalUrl),
  "{{CANONICAL_ORIGIN}}": escapeHtml(canonicalOrigin),
  "{{HERO_AUC}}": heroAuc,
  "{{HERO_CI}}": escapeHtml(heroCi),
  "{{HERO_CV}}": escapeHtml(heroCv),
  "{{CHAMPION_NAME}}": escapeHtml(champion.model_name),
  "{{TEST_N}}": fmtInt(dataset?.test_set_size),
  "{{TRAIN_N}}": fmtInt(dataset?.train_set_size),
  "{{CAL_N}}": fmtInt(dataset?.cal_set_size),
  "{{CLEAN_N}}": fmtInt(dataset?.dataset_size),
  "{{CHAMPION_GINI}}": fmt(champion.gini, 4),
  "{{CHAMPION_KS}}": fmt(champion.ks, 4),
  "{{CHAMPION_PR_AUC}}": fmt(champion.pr_auc, 4),
  "{{CHAMPION_BRIER}}": fmt(champion.brier_score, 4),
  "{{CHAMPION_LOG_LOSS}}": fmt(champion.log_loss, 4),
  "{{CAL_SAMPLE_N}}": fmtInt(calSummary?.cal_sample_size),
  "{{MODEL_COMPARISON_ROWS}}": modelRowsHtml,
  "{{CALIBRATION_DIFF_HTML}}": calComparisonHtml,
  "{{SHAP_BARS_HTML}}": shapBarsHtml,
  "{{DECISION_RULER_HTML}}": rulerHtml,
  "{{PSI_STRIP_HTML}}": psiStripHtml,
  "{{IMBALANCE_NONE_AUC}}": noneRow ? fmt(noneRow.cv_roc_auc_mean, 4) : "Unavailable",
  "{{IMBALANCE_SMOTE_AUC}}": smoteRow ? fmt(smoteRow.cv_roc_auc_mean, 4) : "Unavailable",
  "{{WEIGHTED_BRIER_RAW}}": weightedXgbCal ? fmt(weightedXgbCal.Brier_Raw, 4) : "Unavailable",
  "{{WEIGHTED_BRIER_ISO}}": weightedXgbCal ? fmt(weightedXgbCal.Brier_Isotonic, 4) : "Unavailable",
  "{{DP_BEFORE}}": beforeMit ? fmt(beforeMit.DP_Diff, 4) : "Unavailable",
  "{{DP_AFTER}}": afterMit ? fmt(afterMit.DP_Diff, 4) : "Unavailable",
  "{{EO_BEFORE}}": beforeMit ? fmt(beforeMit.EO_Diff, 4) : "Unavailable",
  "{{EO_AFTER}}": afterMit ? fmt(afterMit.EO_Diff, 4) : "Unavailable",
  "{{AGE_WITH_AUC}}": withAgeRow ? fmt(withAgeRow.ROC_AUC, 4) : "Unavailable",
  "{{AGE_WITHOUT_AUC}}": withoutAgeRow ? fmt(withoutAgeRow.ROC_AUC, 4) : "Unavailable",
  "{{AGE_WITHOUT_EO}}": withoutAgeRow ? fmt(withoutAgeRow.EO_Diff, 4) : "Unavailable",
  "{{GC_AUC}}": gcWinner ? fmt(gcWinner["ROC-AUC"], 4) : "Unavailable",
  "{{GC_CI}}": gcWinner ? escapeHtml(gcWinner["ROC-AUC 95% CI"]) : "Unavailable",
  "{{GC_AGE_DP}}": gcAgeFair ? fmt(gcAgeFair.demographic_parity_difference, 4) : "Unavailable",
  "{{BUILD_GIT_SHA}}": escapeHtml(results.git_sha),
  "{{BUILD_DATE}}": escapeHtml(String(results.generated_at).slice(0, 10)),
  "{{CANONICAL_URL}}": escapeHtml(process.env.CREDITWISE_PUBLIC_URL || "https://creditwise-api.onrender.com/"),
};

let rendered = template;
for (const [token, value] of Object.entries(replacements)) {
  rendered = rendered.replaceAll(token, value);
}

fs.writeFileSync(outPath, rendered, "utf8");
console.log(`Built ${path.relative(repoRoot, outPath)} from web/shared/results.json (${Buffer.byteLength(rendered, "utf8")} bytes).`);
