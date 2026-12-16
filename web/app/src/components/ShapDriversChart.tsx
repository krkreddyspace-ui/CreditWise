import type { FeatureImpact } from "@shared/types";
import { FIELD_UI_META, type ApplicantFieldKey } from "../domain/applicant";
import { safeCell } from "../domain/format";

interface ShapDriversChartProps {
  factors: readonly FeatureImpact[];
}

function getFeatureDisplayName(featureKey: string): string {
  if (featureKey in FIELD_UI_META) {
    return FIELD_UI_META[featureKey as ApplicantFieldKey].label;
  }
  return featureKey.replaceAll("_", " ");
}

export function ShapDriversChart({ factors }: ShapDriversChartProps) {
  if (factors.length === 0) {
    return (
      <p className="muted-text">
        No local SHAP attributions returned for this profile.
      </p>
    );
  }

  const maxAbs = factors.reduce(
    (acc, item) => Math.max(acc, Math.abs(Number(item.shap_value) || 0)),
    0.0001,
  );

  return (
    <ul className="shap-list" aria-label="Top local SHAP feature contributions">
      {factors.map((item) => {
        const val = Number(item.shap_value) || 0;
        const pctWidth = Math.max(4, Math.min(100, (Math.abs(val) / maxAbs) * 100));
        const increases = val >= 0;

        return (
          <li key={item.feature} className="shap-row">
            <div className="shap-row__meta">
              <div className="shap-row__names">
                <span className="shap-row__label">{getFeatureDisplayName(item.feature)}</span>
                <span className="shap-row__raw">
                  <code>{item.feature}</code> ={" "}
                  <span className="measured">{safeCell(item.applicant_value, 2)}</span>
                </span>
              </div>
              <span
                className={`measured shap-row__val ${
                  increases ? "shap-row__val--up" : "shap-row__val--down"
                }`}
              >
                {increases ? "+" : ""}
                {val.toFixed(4)} ({increases ? "Increases risk" : "Decreases risk"})
              </span>
            </div>
            <div className="shap-diverging-track" aria-hidden="true">
              <div className="shap-diverging-half shap-diverging-half--left">
                {!increases ? (
                  <span
                    className="shap-diverging-bar shap-diverging-bar--down"
                    style={{ width: `${pctWidth}%` }}
                  />
                ) : null}
              </div>
              <div className="shap-diverging-axis" />
              <div className="shap-diverging-half shap-diverging-half--right">
                {increases ? (
                  <span
                    className="shap-diverging-bar shap-diverging-bar--up"
                    style={{ width: `${pctWidth}%` }}
                  />
                ) : null}
              </div>
            </div>
          </li>
        );
      })}
    </ul>
  );
}
