import { APPLICANT_FIELD_ORDER, MAX_BATCH_SIZE } from "@shared/openapi-constraints";
import type { ApplicantProfile, SinglePredictionResponse } from "@shared/types";
import {
  DEFAULT_PROFILE,
  getConstraint,
  validateDraftField,
  type ApplicantFieldKey,
} from "./applicant";

export interface CsvRowError {
  rowNumber: number;
  field: string;
  message: string;
}

export interface CsvParseResult {
  validRows: ApplicantProfile[];
  errors: CsvRowError[];
  totalDataRows: number;
  headerError: string | null;
}

function splitCsvLine(line: string): string[] {
  const cells: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      cells.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

export async function parseAndValidateApplicantCsv(
  text: string,
  onProgress?: (processed: number, total: number) => void,
): Promise<CsvParseResult> {
  const cleaned = text.replace(/^\uFEFF/, "");
  const rawLines = cleaned
    .split(/\r?\n/)
    .map((line) => line.trimEnd())
    .filter((line) => line.trim().length > 0);

  if (rawLines.length === 0) {
    return {
      validRows: [],
      errors: [],
      totalDataRows: 0,
      headerError: "The selected CSV file is empty.",
    };
  }

  const headers = splitCsvLine(rawLines[0]);
  const missingHeaders = APPLICANT_FIELD_ORDER.filter((col) => {
    const c = getConstraint(col);
    const requiredHeader = c.required && c.default === null;
    return requiredHeader && !headers.includes(col);
  });

  if (missingHeaders.length > 0) {
    return {
      validRows: [],
      errors: [],
      totalDataRows: Math.max(0, rawLines.length - 1),
      headerError: `Missing required CSV column(s): ${missingHeaders.join(", ")}`,
    };
  }

  const dataLines = rawLines.slice(1);
  if (dataLines.length === 0) {
    return {
      validRows: [],
      errors: [],
      totalDataRows: 0,
      headerError: "CSV contains column headers but no applicant rows.",
    };
  }

  if (dataLines.length > MAX_BATCH_SIZE) {
    return {
      validRows: [],
      errors: [],
      totalDataRows: dataLines.length,
      headerError: `Batch contains ${dataLines.length} rows, exceeding the API maximum of ${MAX_BATCH_SIZE} rows per upload.`,
    };
  }

  const headerIndex = new Map<string, number>();
  headers.forEach((h, idx) => {
    if (!headerIndex.has(h)) {
      headerIndex.set(h, idx);
    }
  });

  const validRows: ApplicantProfile[] = [];
  const errors: CsvRowError[] = [];
  const total = dataLines.length;

  for (let i = 0; i < total; i++) {
    const rowNumber = i + 2; // 1-based line number including header
    const cells = splitCsvLine(dataLines[i]);
    const rowObj = {} as Record<ApplicantFieldKey, number | null>;
    let rowHasError = false;

    for (const key of APPLICANT_FIELD_ORDER) {
      const colIdx = headerIndex.get(key);
      const rawVal = colIdx !== undefined ? (cells[colIdx] ?? "") : "";
      const errMsg = validateDraftField(key, rawVal);
      if (errMsg) {
        errors.push({ rowNumber, field: key, message: errMsg });
        rowHasError = true;
      } else {
        const c = getConstraint(key);
        const trimmed = rawVal.trim();
        if (trimmed === "") {
          rowObj[key] = c.default ?? null;
        } else {
          const parsed = Number(trimmed);
          rowObj[key] = c.type === "integer" ? Math.trunc(parsed) : parsed;
        }
      }
    }

    if (!rowHasError) {
      validRows.push(rowObj as ApplicantProfile);
    }

    if ((i + 1) % 150 === 0 || i + 1 === total) {
      onProgress?.(i + 1, total);
      await yieldFrame();
    }
  }

  return {
    validRows,
    errors,
    totalDataRows: total,
    headerError: null,
  };
}

export function buildSampleBatchCsv(): string {
  const headers = [...APPLICANT_FIELD_ORDER].join(",");
  const row1 = APPLICANT_FIELD_ORDER.map((k) => DEFAULT_PROFILE[k] ?? "").join(",");
  const row2Profile: ApplicantProfile = {
    RevolvingUtilizationOfUnsecuredLines: 0.78,
    age: 34,
    "NumberOfTime30-59DaysPastDueNotWorse": 2,
    DebtRatio: 0.61,
    MonthlyIncome: 3800,
    NumberOfOpenCreditLinesAndLoans: 6,
    NumberOfTimes90DaysLate: 1,
    NumberRealEstateLoansOrLines: 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    NumberOfDependents: 2,
  };
  const row2 = APPLICANT_FIELD_ORDER.map((k) => row2Profile[k] ?? "").join(",");
  return `${headers}\n${row1}\n${row2}\n`;
}

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleWeightedInt(
  rng: () => number,
  values: readonly number[],
  probs: readonly number[],
): number {
  const u = rng();
  let acc = 0;
  for (let i = 0; i < values.length; i++) {
    acc += probs[i];
    if (u <= acc) return values[i];
  }
  return values[values.length - 1];
}

function sampleExpClipped(
  rng: () => number,
  mean: number,
  minVal: number,
  maxVal: number,
): number {
  const u = Math.max(1e-9, 1 - rng());
  const val = -mean * Math.log(u);
  const clipped = Math.min(maxVal, Math.max(minVal, val));
  return Math.round(clipped * 10000) / 10000;
}

/**
 * Deterministic 250-record illustrative sample portfolio matching the Streamlit
 * Batch Studio preloaded dataset (seed=42, all values within OpenAPI bounds).
 */
export function buildPreloadedPortfolioRows(count = 250): ApplicantProfile[] {
  const rng = createSeededRng(42);
  const rows: ApplicantProfile[] = [];
  for (let i = 0; i < count; i++) {
    rows.push({
      RevolvingUtilizationOfUnsecuredLines: sampleExpClipped(rng, 0.35, 0.01, 2.5),
      age: 21 + Math.floor(rng() * 57),
      "NumberOfTime30-59DaysPastDueNotWorse": sampleWeightedInt(
        rng,
        [0, 1, 2, 3],
        [0.75, 0.15, 0.07, 0.03],
      ),
      DebtRatio: sampleExpClipped(rng, 0.38, 0.05, 3.0),
      MonthlyIncome: 2200 + Math.floor(rng() * 16300),
      NumberOfOpenCreditLinesAndLoans: 2 + Math.floor(rng() * 20),
      NumberOfTimes90DaysLate: sampleWeightedInt(rng, [0, 1, 2], [0.88, 0.09, 0.03]),
      NumberRealEstateLoansOrLines: sampleWeightedInt(
        rng,
        [0, 1, 2, 3],
        [0.4, 0.42, 0.14, 0.04],
      ),
      "NumberOfTime60-89DaysPastDueNotWorse": sampleWeightedInt(rng, [0, 1], [0.92, 0.08]),
      NumberOfDependents: sampleWeightedInt(rng, [0, 1, 2, 3], [0.5, 0.25, 0.18, 0.07]),
    });
  }
  return rows;
}

export function buildPreloadedPortfolioCsv(count = 250): string {
  const headers = [...APPLICANT_FIELD_ORDER].join(",");
  const rows = buildPreloadedPortfolioRows(count);
  const lines = rows.map((row) => APPLICANT_FIELD_ORDER.map((k) => row[k] ?? "").join(","));
  return `${headers}\n${lines.join("\n")}\n`;
}

export const MAX_CSV_BYTES = 2 * 1024 * 1024; // 2 MB browser upload guard

function escapeCsvCell(value: unknown): string {
  const raw = String(value ?? "");
  const isNumeric = typeof value === "number" && Number.isFinite(value);
  // Neutralize spreadsheet formula triggers (CWE-1236) on untrusted string cells
  const safe =
    !isNumeric && /^[=+\-@\t\r]/.test(raw)
      ? `'${raw}`
      : raw;
  if (safe.includes(",") || safe.includes('"') || safe.includes("\n") || safe.includes("\r")) {
    return `"${safe.replaceAll('"', '""')}"`;
  }
  return safe;
}

export function buildScoredBatchCsv(
  applicants: readonly ApplicantProfile[],
  predictions: readonly SinglePredictionResponse[],
): string {
  const headers = [
    "row_index",
    "probability",
    "probability_percentage",
    "risk_category",
    "decision_support",
    ...APPLICANT_FIELD_ORDER,
  ];
  const lines = [headers.join(",")];

  applicants.forEach((app, idx) => {
    const pred = predictions[idx];
    const row = [
      idx + 1,
      pred ? pred.probability.toFixed(6) : "",
      pred ? pred.probability_percentage.toFixed(2) : "",
      pred ? pred.risk_category : "",
      pred ? pred.decision_support : "",
      ...APPLICANT_FIELD_ORDER.map((k) => app[k] ?? ""),
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  });

  return `${lines.join("\n")}\n`;
}
