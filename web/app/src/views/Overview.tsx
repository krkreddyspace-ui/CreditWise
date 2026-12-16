import type { ConsoleRouteId } from "../components/AppShell";

const shortcuts = [
  ["what-if", "What-If simulator", "See how changing an applicant’s details affects their score."],
  ["model", "Model performance", "Compare models, calibration and fairness metrics."],
  ["monitoring", "Monitoring", "Review logged predictions and check for data drift."],
] as const;

export function Overview({ onNavigate }: { onNavigate: (route: ConsoleRouteId) => void }) {
  return (
    <div className="overview">
      <section className="silk">
        <h1>Credit risk dashboard</h1>
        <p>Assess one applicant or score a batch from a CSV file.</p>
        <div className="head-actions">
          <button className="btn btn--primary" onClick={() => onNavigate("assess")}>
            <span aria-hidden="true">＋</span> New assessment
          </button>
          <button className="btn btn--secondary" onClick={() => onNavigate("batch")}>
            Batch scoring
          </button>
        </div>
      </section>
      <nav className="overview-links" aria-label="Analysis tools">
        {shortcuts.map(([route, label, description]) => (
          <button className="studio-card" key={route} onClick={() => onNavigate(route)}>
            <strong>{label} <span aria-hidden="true">→</span></strong>
            {description}
          </button>
        ))}
      </nav>
    </div>
  );
}
