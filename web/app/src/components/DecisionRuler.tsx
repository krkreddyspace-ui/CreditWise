import type { ConformalResponse, DecisionThresholdsResponse } from "@shared/types";
import { computeRulerGeometry } from "../domain/applicant";
import { formatPctPoints } from "../domain/format";

interface DecisionRulerProps {
  probability: number;
  thresholds?: DecisionThresholdsResponse | null;
  conformal?: ConformalResponse | null;
  baselineProbability?: number | null;
  compact?: boolean;
}

export function DecisionRuler({
  probability,
  thresholds,
  conformal,
  baselineProbability = null,
  compact = false,
}: DecisionRulerProps) {
  const interval = conformal
    ? { lowerBound: conformal.lower_bound, upperBound: conformal.upper_bound }
    : null;
  const geo = computeRulerGeometry(probability, thresholds, interval);
  const baseGeo =
    baselineProbability !== null
      ? computeRulerGeometry(baselineProbability, thresholds, null)
      : null;

  const costRow = thresholds?.cost_comparison?.find((row) =>
    String(row.Policy ?? "").startsWith("Cost-Optimized"),
  );

  const lowCutoffPct = Math.round(geo.classification.lowMax * 100);
  const medCutoffPct = Math.round(geo.classification.mediumMax * 100);

  return (
    <div className={`ruler-widget ${compact ? "ruler-widget--compact" : ""}`}>
      <div className="ruler-widget__head">
        <span className="ruler-widget__title">Decision threshold ruler</span>
        <span className="measured ruler-widget__readout">
          {formatPctPoints(geo.pointPct, 2)} · {geo.classification.label}
        </span>
      </div>

      <div
        className="ruler-canvas"
        role="img"
        aria-label={`Decision ruler at ${geo.pointPct.toFixed(1)}% default probability, classified as ${geo.classification.label} (${geo.classification.decisionSupport}). Low threshold ${lowCutoffPct}%, High threshold ${medCutoffPct}%.${
          geo.lowerPct !== null && geo.upperPct !== null
            ? ` Conformal interval spans ${geo.lowerPct.toFixed(1)}% to ${geo.upperPct.toFixed(1)}%.`
            : ""
        }`}
      >
        <div className="ruler-zones">
          <div className="ruler-zone ruler-zone--low" style={{ width: `${geo.lowPct}%` }}>
            <span className="ruler-zone__tag">Low (&lt;{lowCutoffPct}%)</span>
          </div>
          <div className="ruler-zone ruler-zone--review" style={{ width: `${geo.reviewPct}%` }}>
            <span className="ruler-zone__tag">
              Review ({lowCutoffPct}–{medCutoffPct}%)
            </span>
          </div>
          <div className="ruler-zone ruler-zone--high" style={{ width: `${geo.highPct}%` }}>
            <span className="ruler-zone__tag">High (&ge;{medCutoffPct}%)</span>
          </div>
        </div>

        <div className="ruler-scale-row">
          <div className="ruler-tick" style={{ left: "0%" }}>
            <span>0%</span>
          </div>
          <div className="ruler-tick" style={{ left: `${geo.lowPct}%` }}>
            <span>{lowCutoffPct}%</span>
          </div>
          <div className="ruler-tick" style={{ left: `${geo.lowPct + geo.reviewPct}%` }}>
            <span>{medCutoffPct}%</span>
          </div>
          <div className="ruler-tick ruler-tick--end" style={{ left: "100%" }}>
            <span>100%</span>
          </div>
        </div>

        {geo.lowerPct !== null && geo.upperPct !== null ? (
          <div
            className="ruler-interval"
            style={{
              left: `${geo.lowerPct}%`,
              width: `${Math.max(1.2, geo.upperPct - geo.lowerPct)}%`,
            }}
            title={`95% conformal bounds: ${geo.lowerPct.toFixed(1)}% – ${geo.upperPct.toFixed(1)}%`}
          >
            <span className="ruler-interval__cap ruler-interval__cap--left" />
            <span className="ruler-interval__cap ruler-interval__cap--right" />
          </div>
        ) : null}

        {baseGeo ? (
          <div
            className="ruler-marker ruler-marker--baseline"
            style={{ left: `${baseGeo.pointPct}%` }}
            title={`Original baseline: ${baseGeo.pointPct.toFixed(2)}%`}
          >
            <span className="ruler-marker__stem" />
          </div>
        ) : null}

        <div
          className="ruler-marker ruler-marker--point"
          style={{ left: `${geo.pointPct}%` }}
          title={`Estimated risk: ${geo.pointPct.toFixed(2)}%`}
        >
          <span className="ruler-marker__pin" />
          <span className="ruler-marker__stem" />
        </div>
      </div>

      <p className="ruler-text-alt">
        <strong>Classification ({geo.classification.decisionSupport}):</strong> Estimated probability{" "}
        <span className="measured">{formatPctPoints(geo.pointPct, 2)}</span> falls in the{" "}
        <strong>{geo.classification.label}</strong> band (Approve &lt;{" "}
        <span className="measured">{lowCutoffPct}%</span>, Review{" "}
        <span className="measured">
          {lowCutoffPct}%–{medCutoffPct}%
        </span>
        , High &ge; <span className="measured">{medCutoffPct}%</span>).
        {geo.lowerPct !== null && geo.upperPct !== null ? (
          <>
            {" "}
            Conformal {Math.round(conformal?.confidence_percentage ?? 95)}% interval{" "}
            <span className="measured">
              [{formatPctPoints(geo.lowerPct, 1)}, {formatPctPoints(geo.upperPct, 1)}]
            </span>
            {geo.intervalSpansBoundary
              ? " crosses a decision cutoff, indicating boundary uncertainty."
              : " remains inside this band."}
          </>
        ) : null}
      </p>

      {!compact && costRow ? (
        <p className="ruler-cost-note">
          Calibration-split cost-policy reference: Approve &lt;{" "}
          <span className="measured">
            {formatPctPoints(Number(costRow.t_approve ?? 0.05) * 100, 0)}
          </span>
          , Decline &ge;{" "}
          <span className="measured">
            {formatPctPoints(Number(costRow.t_decline ?? 0.2) * 100, 0)}
          </span>{" "}
          (academic unit-economics comparison only; active API rules shown above).
        </p>
      ) : null}
    </div>
  );
}
