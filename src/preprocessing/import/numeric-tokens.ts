/**
 * P-05 numeric token edge cases for Float/Integer commit.
 *
 * - Infinity spellings → ±Inf
 * - Other Float64 overflow → reported (not silently Inf)
 * - Underflow to zero → warning; store 0 only after user accepts
 * - Invalid tokens → block unless mark missing or keep Text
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
        "Float64 overflow — Inf is stored only for recognized infinity spellings (P-05)",
    };
  }

  if (n === 0 && !isExplicitZero(raw, decimal)) {
    return {
      kind: "underflow",
      value: 0,
      token: raw,
      detail:
        "Underflow to zero — store as 0 only after the user accepts (P-05)",
    };
  }

  const sig = significantDigitCount(normalized);
  // binary64 has ~15–17 decimal digits of precision.
  if (sig > 17 && Number.isFinite(n)) {
    return {
      kind: "excess_precision",
      value: n,
      token: raw,
      detail: `Excess precision (${sig} significant digits) beyond binary64 — reported (P-05)`,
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
  /**
   * Keep these columns as Text instead of Float when invalid/overflow blocks.
   * Applied by the UI via type override; listed here for diagnostics.
   */
  keepAsTextColumns: readonly string[];
  /** Acknowledge excess-precision rounding for these columns. */
  acceptExcessPrecisionColumns: readonly string[] | "*";
}

export const DEFAULT_NUMERIC_COMMIT_POLICY: NumericCommitPolicy = {
  acceptUnderflowColumns: [],
  invalidToMissingColumns: [],
  keepAsTextColumns: [],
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
 * Apply P-05 commit gates for a Float column's issues.
 */
export function gateFloatIssues(
  issues: ColumnNumericIssues,
  policy: NumericCommitPolicy,
): NumericGateResult {
  const errors: string[] = [];
  const warnings: string[] = [];
  const col = issues.columnName;

  if (policy.keepAsTextColumns.includes(col)) {
    return { ok: true, errors: [], warnings: [] };
  }

  if (issues.overflow.length) {
    errors.push(
      `Column "${col}": ${issues.overflow.length} overflow token(s) (e.g. ${issues.overflow[0]!.token}). ` +
        `Inf is only for infinity spellings; mark Text or fix tokens (P-05).`,
    );
  }

  if (issues.underflow.length) {
    if (accepts(policy.acceptUnderflowColumns, col)) {
      warnings.push(
        `Column "${col}": ${issues.underflow.length} underflow token(s) stored as 0 after acceptance (P-05).`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.underflow.length} underflow-to-zero token(s) (e.g. ${issues.underflow[0]!.token}). ` +
          `Accept underflow or keep as Text (P-05).`,
      );
    }
  }

  if (issues.invalid.length) {
    if (policy.invalidToMissingColumns.includes(col)) {
      warnings.push(
        `Column "${col}": ${issues.invalid.length} invalid token(s) marked missing (P-05).`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.invalid.length} invalid numeric token(s) (e.g. ${issues.invalid[0]!.token}). ` +
          `Mark missing, keep as Text, or fix tokens (P-05).`,
      );
    }
  }

  if (issues.excessPrecision.length) {
    if (accepts(policy.acceptExcessPrecisionColumns, col)) {
      warnings.push(
        `Column "${col}": ${issues.excessPrecision.length} excess-precision token(s) rounded to binary64 after acceptance (P-05).`,
      );
    } else {
      errors.push(
        `Column "${col}": ${issues.excessPrecision.length} excess-precision token(s) (e.g. ${issues.excessPrecision[0]!.token}). ` +
          `Acknowledge rounding or keep as Text (P-05).`,
      );
    }
  }

  return { ok: errors.length === 0, errors, warnings };
}
