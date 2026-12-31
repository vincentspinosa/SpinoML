/**
 * Edge cases of the numbers of a Float column.
 *
 * - Infinity spellings → ±Inf
 * - Other Float64 overflow → reported (not silently Inf)
 * - Underflow to zero → reported; stored as 0 only when it is accepted
 * - Invalid tokens → the import stops, unless they are made missing or the column is a text
 * - Excess precision beyond binary64 → reported
 */

export type NumericTokenKind =
  | "ok"
  | "infinity"
  | "overflow"
  | "underflow"
  | "invalid"
  | "excess_precision";

export interface NumericTokenReport {
  kind: NumericTokenKind;
  /** Parsed value when kind is ok | infinity | underflow (0) | excess_precision (rounded). */
  value: number | null;
  token: string;
  detail: string;
}

const INF_POS = new Set(["inf", "+inf", "infinity", "+infinity"]);
const INF_NEG = new Set(["-inf", "-infinity"]);

/** Exact zero spellings that are not underflow. */
function isExplicitZero(tok: string, decimal: string): boolean {
  const normalized =
    decimal === "." ? tok.trim() : tok.trim().split(decimal).join(".");
  return /^[+-]?0+(?:\.0+)?(?:[eE][+-]?0+)?$/.test(normalized);
}

function significantDigitCount(normalized: string): number {
  // Strip sign, decimal point, and exponent for a rough significant-digit count.
  const noExp = normalized.replace(/[eE][+-]?\d+$/, "");
  const digits = noExp.replace(/^[+-]/, "").replace(".", "").replace(/^0+/, "");
  return digits.length;
}

/**
 * Classify a non-missing numeric token intended for Float storage.
 */
export function classifyFloatToken(
  tok: string,
  decimal: string = ".",
): NumericTokenReport {
  const raw = tok.trim();
  const lower = raw.toLowerCase();

  if (INF_POS.has(lower)) {
    return {
      kind: "infinity",
      value: Infinity,
      token: raw,
      detail: "Recognized positive infinity spelling",
    };
  }
  if (INF_NEG.has(lower)) {
    return {
      kind: "infinity",
      value: -Infinity,
      token: raw,
      detail: "Recognized negative infinity spelling",
    };
  }

  const normalized = decimal === "." ? raw : raw.split(decimal).join(".");
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(normalized)) {
    return {
      kind: "invalid",
      value: null,
      token: raw,
      detail: "Token is not a valid numeric literal",
    };
  }

  const n = Number(normalized);
  if (Number.isNaN(n)) {
    return {
      kind: "invalid",
      value: null,
      token: raw,
      detail: "Token evaluated to NaN",
    };
  }

  if (n === Infinity || n === -Infinity) {
    return {
      kind: "overflow",
      value: null,
      token: raw,
      detail:
        "Float64 overflow — Inf is stored only for recognized infinity spellings",
    };
  }

  if (n === 0 && !isExplicitZero(raw, decimal)) {
    return {
      kind: "underflow",
      value: 0,
      token: raw,
      detail:
        "Underflow to zero — store as 0 only after the user accepts",
    };
  }

  const sig = significantDigitCount(normalized);
  // binary64 has ~15–17 decimal digits of precision.
  if (sig > 17 && Number.isFinite(n)) {
    return {
      kind: "excess_precision",
      value: n,
      token: raw,
      detail: `Excess precision (${sig} significant digits) beyond binary64 — reported`,
    };
  }

  return { kind: "ok", value: n, token: raw, detail: "Finite Float64" };
}

export interface ColumnNumericIssues {
  columnName: string;
  overflow: NumericTokenReport[];
  underflow: NumericTokenReport[];
  invalid: NumericTokenReport[];
  excessPrecision: NumericTokenReport[];
}

export interface NumericCommitPolicy {
  /** Accept underflow→0 for these columns (or "*" for all). */
  acceptUnderflowColumns: readonly string[] | "*";
  /** Treat invalid tokens as missing for these columns. */
  invalidToMissingColumns: readonly string[];
  /** Acknowledge excess-precision rounding for these columns. */
  acceptExcessPrecisionColumns: readonly string[] | "*";
}

export const DEFAULT_NUMERIC_COMMIT_POLICY: NumericCommitPolicy = {
  acceptUnderflowColumns: [],
  invalidToMissingColumns: [],
  acceptExcessPrecisionColumns: [],
};

function accepts(
  list: readonly string[] | "*",
  columnName: string,
): boolean {
  return list === "*" || list.includes(columnName);
}

/**
 * Scan float-intended tokens and return per-column issues.
 */
export function collectFloatIssues(
  columnName: string,
  tokens: string[],
  missingTokens: readonly string[],
  decimal: string = ".",
): ColumnNumericIssues {
  const issue: ColumnNumericIssues = {
    columnName,
    overflow: [],
    underflow: [],
    invalid: [],
    excessPrecision: [],
  };
  for (const tok of tokens) {
    if (missingTokens.includes(tok)) continue;
    const r = classifyFloatToken(tok, decimal);
    switch (r.kind) {
      case "overflow":
        issue.overflow.push(r);
        break;
      case "underflow":
        issue.underflow.push(r);
        break;
      case "invalid":
        issue.invalid.push(r);
        break;
      case "excess_precision":
        issue.excessPrecision.push(r);
        break;
      default:
        break;
    }
  }
  return issue;
}

export interface NumericGateResult {
  ok: boolean;
  errors: string[];
  warnings: string[];
}

/**
 * Apply the commit gates for a Float column's issues.
 */
export function gateFloatIssues(
  issues: ColumnNumericIssues,
  policy: NumericCommitPolicy,
): NumericGateResult {
  const errors: string[] = [];
  const warnings: string[] = [];
  const col = issues.columnName;

  if (issues.overflow.length) {
    errors.push(
      `Column "${col}": ${issues.overflow.length} number(s) too large to hold (for example ${issues.overflow[0]!.token}). ` +
        `Correct the file, or read the column as text: columns: [{ name: "${col}", type: "Text" }].`,
    );
  }

  if (issues.underflow.length) {
    if (accepts(policy.acceptUnderflowColumns, col)) {
      warnings.push(
        `Column "${col}": ${issues.underflow.length} number(s) too small for a computer number were stored as 0.`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.underflow.length} number(s) too small for a computer number (e.g. ${issues.underflow[0]!.token}). ` +
          `Give numericPolicy: { underflow: true } to store them as 0, or read the column as Text.`,
      );
    }
  }

  if (issues.invalid.length) {
    if (policy.invalidToMissingColumns.includes(col)) {
      warnings.push(
        `Column "${col}": ${issues.invalid.length} value(s) that are not numbers became missing.`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.invalid.length} value(s) that are not numbers (e.g. ${issues.invalid[0]!.token}). ` +
          `Give columns: [{ name: "${col}", type: "Float", convertFailuresToMissing: true }] to make them missing, or read the column as Text.` +
          (/\d\s*(\p{L}{1,5}[²³]?|\p{Sc}|%|°\p{L}?)$|^\p{Sc}\s*\d/u.test(issues.invalid[0]!.token.trim()) ? " Numbers in several units: fixData converts them." : ""),
      );
    }
  }

  if (issues.excessPrecision.length) {
    if (accepts(policy.acceptExcessPrecisionColumns, col)) {
      warnings.push(
        `Column "${col}": ${issues.excessPrecision.length} number(s) with more digits than a number can hold (about 17) were rounded.`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.excessPrecision.length} number(s) with more digits than a number can hold (e.g. ${issues.excessPrecision[0]!.token}). ` +
          `Give numericPolicy: { excess: true } to round them, or read the column as Text.`,
      );
    }
  }

  return { ok: errors.length === 0, errors, warnings };
}
