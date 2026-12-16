export function formatPercent(ratio: number | null | undefined, digits = 2): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) {
    return "Unavailable";
  }
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function formatPctPoints(pct: number | null | undefined, digits = 2): string {
  if (pct === null || pct === undefined || !Number.isFinite(pct)) {
    return "Unavailable";
  }
  return `${pct.toFixed(digits)}%`;
}

export function formatSignedPctPoints(deltaPp: number | null | undefined, digits = 2): string {
  if (deltaPp === null || deltaPp === undefined || !Number.isFinite(deltaPp)) {
    return "Unavailable";
  }
  const sign = deltaPp > 0 ? "+" : "";
  return `${sign}${deltaPp.toFixed(digits)} pp`;
}

export function formatDecimal(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return value.toFixed(digits);
}

export function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return Math.round(value).toLocaleString("en-US");
}

export function formatUsd(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

export function formatIsoDate(raw: string | null | undefined): string {
  if (!raw || raw === "unknown") {
    return "Unknown";
  }
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return parsed.toISOString().slice(0, 10);
}

export function safeCell(value: unknown, digits = 4): string {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      return "—";
    }
    return Number.isInteger(value) ? value.toLocaleString("en-US") : value.toFixed(digits);
  }
  return String(value);
}
