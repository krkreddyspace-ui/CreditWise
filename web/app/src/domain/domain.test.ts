import { MAX_BATCH_SIZE } from "@shared/openapi-constraints";
import { describe, expect, it } from "vitest";
import {
  classifyProbabilityBand,
  computeRulerGeometry,
  DEFAULT_PROFILE,
  mapApiFieldErrors,
  profileToDraft,
  validateAndBuildProfile,
  validateDraftField,
} from "./applicant";
import {
  buildPreloadedPortfolioCsv,
  buildSampleBatchCsv,
  buildScoredBatchCsv,
  parseAndValidateApplicantCsv,
} from "./csv";
import {
  formatDecimal,
  formatIsoDate,
  formatPctPoints,
  formatPercent,
  formatSignedPctPoints,
} from "./format";

describe("format helpers", () => {
  it("formats percentages, signed deltas, decimals, and dates safely", () => {
    expect(formatPercent(0.1842, 2)).toBe("18.42%");
    expect(formatPercent(null)).toBe("Unavailable");
    expect(formatPctPoints(7.5, 1)).toBe("7.5%");
    expect(formatSignedPctPoints(4.25, 2)).toBe("+4.25 pp");
    expect(formatSignedPctPoints(-2.5, 2)).toBe("-2.50 pp");
    expect(formatDecimal(0.862, 4)).toBe("0.8620");
    expect(formatIsoDate("2026-12-16T06:25:53+00:00")).toBe("2026-12-16");
    expect(formatIsoDate("unknown")).toBe("Unknown");
  });
});

describe("OpenAPI validation, 422 mapping, and decision bands", () => {
  it("validates fields using OpenAPI bounds and applies defaults for optional blanks", () => {
    const draft = profileToDraft(DEFAULT_PROFILE);
    draft.MonthlyIncome = "";
    draft.NumberOfDependents = "";
    const res = validateAndBuildProfile(draft);
    expect(res.errors).toEqual({});
    expect(res.profile?.MonthlyIncome).toBe(5500);
    expect(res.profile?.NumberOfDependents).toBe(1);

    expect(validateDraftField("age", "17")).toMatch(/at least 18/i);
    expect(validateDraftField("age", "25.5")).toMatch(/whole integer/i);
    expect(validateDraftField("RevolvingUtilizationOfUnsecuredLines", "-0.1")).toMatch(/at least 0/i);
  });

  it("maps FastAPI 422 field_errors back to exact ApplicantProfile field keys", () => {
    const mapped = mapApiFieldErrors([
      {
        field: "age",
        loc: ["body", "age"],
        message: "Input should be greater than or equal to 18",
        type: "greater_than_equal",
      },
      {
        field: "NumberOfTime30_59DaysPastDueNotWorse",
        loc: ["body", "NumberOfTime30-59DaysPastDueNotWorse"],
        message: "Input should be less than or equal to 50",
        type: "less_than_equal",
      },
    ]);
    expect(mapped.age).toContain("18");
    expect(mapped["NumberOfTime30-59DaysPastDueNotWorse"]).toContain("50");
  });

  it("classifies bands and computes ruler geometry with boundary-spanning conformal interval", () => {
    const bandLow = classifyProbabilityBand(0.12);
    const bandMed = classifyProbabilityBand(0.35);
    const bandHigh = classifyProbabilityBand(0.72);
    expect(bandLow.category).toBe("low");
    expect(bandMed.category).toBe("medium");
    expect(bandHigh.category).toBe("high");

    const geo = computeRulerGeometry(0.28, null, { lowerBound: 0.15, upperBound: 0.42 });
    expect(geo.pointPct).toBe(28);
    expect(geo.lowerPct).toBe(15);
    expect(geo.upperPct).toBe(42);
    expect(geo.intervalSpansBoundary).toBe(true);
  });
});

describe("CSV parser and serializer", () => {
  it("parses valid sample CSV and exports scored rows", async () => {
    const sample = buildSampleBatchCsv();
    const parsed = await parseAndValidateApplicantCsv(sample);
    expect(parsed.headerError).toBeNull();
    expect(parsed.errors).toEqual([]);
    expect(parsed.validRows).toHaveLength(2);

    const exported = buildScoredBatchCsv(parsed.validRows, [
      {
        probability: 0.12,
        probability_percentage: 12,
        risk_category: "Low Risk",
        decision_support: "Favorable",
        disclaimer: "Academic prototype",
      },
      {
        probability: 0.65,
        probability_percentage: 65,
        risk_category: "High Risk",
        decision_support: "High Risk — Further Review Required",
        disclaimer: "Academic prototype",
      },
    ]);
    expect(exported).toContain("row_index,probability,probability_percentage,risk_category");
    expect(exported).toContain("1,0.120000,12.00,Low Risk");
  });

  it("neutralizes spreadsheet formula-injection triggers in exported string cells", () => {
    const exported = buildScoredBatchCsv(
      [DEFAULT_PROFILE],
      [
        {
          probability: 0.15,
          probability_percentage: 15,
          risk_category: "=CMD|'/C calc'!A0",
          decision_support: "@SUM(1,2)",
          disclaimer: "+test",
        },
      ],
    );
    expect(exported).toContain("'=CMD");
    expect(exported).toContain("'@SUM(1,2)");
    expect(exported).toContain("0.150000");
  });

  it("rejects empty files, invalid row bounds, and oversized batches", async () => {
    const empty = await parseAndValidateApplicantCsv("   ");
    expect(empty.headerError).toMatch(/empty/i);

    const badRow = [
      "RevolvingUtilizationOfUnsecuredLines,age,DebtRatio,NumberOfOpenCreditLinesAndLoans,NumberRealEstateLoansOrLines",
      "0.2,12,0.3,4,1",
    ].join("\n");
    const invalid = await parseAndValidateApplicantCsv(badRow);
    expect(invalid.validRows).toHaveLength(0);
    expect(invalid.errors).toHaveLength(1);
    expect(invalid.errors[0]).toMatchObject({ rowNumber: 2, field: "age" });

    const header =
      "RevolvingUtilizationOfUnsecuredLines,age,DebtRatio,NumberOfOpenCreditLinesAndLoans,NumberRealEstateLoansOrLines";
    const row = "0.2,40,0.3,4,1";
    const tooMany = [header, ...Array(MAX_BATCH_SIZE + 1).fill(row)].join("\n");
    const over = await parseAndValidateApplicantCsv(tooMany);
    expect(over.headerError).toMatch(/exceeding the API maximum/i);
  });

  it("generates a deterministic 250-row preloaded portfolio within OpenAPI constraints", async () => {
    const csvA = buildPreloadedPortfolioCsv(250);
    const csvB = buildPreloadedPortfolioCsv(250);
    expect(csvA).toBe(csvB);

    const parsed = await parseAndValidateApplicantCsv(csvA);
    expect(parsed.headerError).toBeNull();
    expect(parsed.errors).toEqual([]);
    expect(parsed.validRows).toHaveLength(250);
  });
});
