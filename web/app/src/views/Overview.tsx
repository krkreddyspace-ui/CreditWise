import type { ConsoleRouteId } from "../components/AppShell";
import results from "@shared/results.json";

const shortcuts = [
  ["what-if", "What-If simulator", "Change inputs and compare scores side by side."],
  ["model", "Model performance", "Review accuracy, calibration and fairness."],
  ["monitoring", "Monitoring", "Track logged predictions and changes in the data."],
] as const;

const { champion, dataset } = results.blocks;

export function Overview({ onNavigate }: { onNavigate: (route: ConsoleRouteId) => void }) {
  return (
    <div className="overview">
      <section className="risk-hero">
        <div className="hero-copy">
          <span className="eyebrow">Credit risk dashboard</span>
          <h1 aria-label="Credit risk dashboard">Understand<br />credit risk with<br /><em>confidence.</em></h1>
          <p>Estimate two-year delinquency risk, explore what drives it and see how a change could affect the score.</p>
          <div className="head-actions">
            <button className="btn btn--primary" onClick={() => onNavigate("assess")}>
              New assessment <span aria-hidden="true"><i className="go-arrow" aria-hidden="true" /></span>
            </button>
            <button className="btn btn--secondary" onClick={() => onNavigate("batch")}>Batch scoring</button>
          </div>
        </div>
        <button className="benchmark-art" onClick={() => onNavigate("model")} aria-label="View model benchmark details">
          <span className="benchmark-back">
            <span className="benchmark-title">Published benchmark <span><i className="go-arrow" aria-hidden="true" /></span></span>
            <span className="benchmark-name">{champion.model_name}</span>
            <span className="benchmark-stats">
              <span>Test records<b>{dataset.test_set_size.toLocaleString("en-US")}</b></span>
              <span>Features<b>{champion.n_features}</b></span>
            </span>
            <span className="benchmark-tail">5-fold CV <b>{champion.cv_roc_auc_mean.toFixed(4)}</b>
              Gini <b>{champion.gini.toFixed(4)}</b>KS <b>{champion.ks.toFixed(4)}</b>
            </span>
          </span>
          <span className="benchmark-front">
            Test ROC-AUC
            <strong>{champion.roc_auc.toFixed(4)}</strong>
            <span className="signal" aria-hidden="true" />
          </span>
        </button>
      </section>
      <nav className="overview-links" aria-label="Analysis tools">
        {shortcuts.map(([route, label, description]) => (
          <button className="studio-card" key={route} onClick={() => onNavigate(route)}>
            <span className={"mini-graphic " + route} aria-hidden="true">
              {route === "what-if" && [32,49,38,74,45,87,60,93].map(h => <i key={h} style={{height: h+"%"}} />)}
            </span>
            <strong>{label} <span aria-hidden="true"><i className="go-arrow" aria-hidden="true" /></span></strong>
            {description}
          </button>
        ))}
      </nav>
    </div>
  );
}
