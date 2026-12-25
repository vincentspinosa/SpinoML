/**
 * Deterministic type inference (F-09) and identifier-like flags (F-11).
 */

import type { InferenceLabel, StoredColumnType } from "../../dataset/types";
import {
  BOOLEAN_FALSE,
  BOOLEAN_TRUE,
  INT64_MAX,
  INT64_MIN,
} from "./defaults";
import {
  FACTORY_DATE_FORMAT,
  analyzeDateAmbiguity,
  parseDateWithFormat,
  parseDatetimeToken,
  type DateFormatId,
} from "./dates";

export interface InferenceResult {
  /** Stored type after Numeric resolution (F-02). */
  storedType: StoredColumnType;
  /** Import-time label; may be Numeric before Integer/Float split. */
  inferenceLabel: InferenceLabel;
  /** Rule that fired (for UI explanation). */
  rule: string;
  identifierLike: boolean;
}

/** Boolean token sets (lower case); factory sets by default (IMP-12). */
export interface BooleanSets {
  true: ReadonlySet<string>;
  false: ReadonlySet<string>;
}

export const FACTORY_BOOLEAN_SETS: BooleanSets = { true: BOOLEAN_TRUE, false: BOOLEAN_FALSE };

function isBooleanToken(tok: string, sets: BooleanSets = FACTORY_BOOLEAN_SETS): boolean {
  const t = tok.trim().toLowerCase();
  return sets.true.has(t) || sets.false.has(t);
}

function hasLeadingZeroIdentifier(tok: string): boolean {
  const t = tok.trim();
  // "0" alone is a legitimate integer; "01", "007", "-01" are identifiers.
  return /^-?0\d/.test(t);
}

function isIntegerToken(tok: string): boolean {
  const t = tok.trim();
  if (t.length === 0) return false;
  if (hasLeadingZeroIdentifier(t)) return false;
  if (!/^-?\d+$/.test(t)) return false;
  try {
    const v = BigInt(t);
    return v >= INT64_MIN && v <= INT64_MAX;
  } catch {
    return false;
  }
}

function isFloatToken(tok: string, decimal: string): boolean {
  const t = tok.trim();
  if (t.length === 0) return false;
  const lower = t.toLowerCase();
  if (lower === "inf" || lower === "+inf" || lower === "-inf" || lower === "infinity" || lower === "+infinity" || lower === "-infinity") {
    return true;
  }
  // Normalize configured decimal separator to '.'.
  const normalized =
    decimal === "." ? t : t.split(decimal).join(".");
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(normalized)) {
    return false;
  }
  const n = Number(normalized);
  return n === Infinity || n === -Infinity || Number.isFinite(n);
}

/**
 * Infer type from non-missing trimmed tokens for one column.
 * `name` is used only for the F-11 name rule.
 * `dateFormat` defaults to ISO-8601; non-ISO requires an explicit pick (P-03).
 */
export function inferColumnType(
  name: string,
  tokens: string[],
  decimalSeparator: string = ".",
  dateFormat: DateFormatId = FACTORY_DATE_FORMAT,
  booleanSets: BooleanSets = FACTORY_BOOLEAN_SETS,
): InferenceResult {
  const nonMissing = tokens.map((t) => t.trim()).filter((t) => t.length > 0);

  if (nonMissing.length === 0) {
    // All missing: store as Text until the user overrides (no silent Numeric).
    return {
      storedType: "Text",
      inferenceLabel: "Text",
      rule: "all_missing_default_text",
      identifierLike: isIdentifierName(name),
    };
  }

  if (nonMissing.every((t) => isBooleanToken(t, booleanSets))) {
    return finish(name, "Boolean", "Boolean", "boolean_tokens", nonMissing);
  }

  // Leading-zero identifiers are never Integer/Float (F-09).
  if (nonMissing.some(hasLeadingZeroIdentifier)) {
    // Fall through to categorical / text rules.
  } else if (nonMissing.every(isIntegerToken)) {
    return finish(name, "Integer", "Numeric", "integer_tokens", nonMissing);
  } else if (nonMissing.every((t) => isFloatToken(t, decimalSeparator))) {
    const allInt = nonMissing.every(isIntegerToken);
    if (allInt) {
      return finish(name, "Integer", "Numeric", "numeric_all_integer", nonMissing);
    }
    return finish(name, "Float", "Numeric", "float_tokens", nonMissing);
  }

  // P-03: default ISO only. With an explicit format, parse that format.
  if (nonMissing.every((t) => parseDateWithFormat(t, dateFormat) !== null)) {
    const rule =
      dateFormat === FACTORY_DATE_FORMAT ? "iso_date" : `date_format_${dateFormat}`;
    return finish(name, "Date", "Date", rule, nonMissing);
  }

  if (nonMissing.every((t) => parseDatetimeToken(t, dateFormat) !== null)) {
    const rule =
      dateFormat === FACTORY_DATE_FORMAT
        ? "iso_datetime"
        : `datetime_format_${dateFormat}`;
    return finish(name, "Datetime", "Datetime", rule, nonMissing);
  }

  // Non-ISO date-like tokens without a picker stay Text/Categorical (no locale guess).
  const amb = analyzeDateAmbiguity(nonMissing);
  if (amb.ambiguous && dateFormat === FACTORY_DATE_FORMAT) {
    // Fall through — do not invent Date until the user picks a format.
  }

  const unique = new Set(nonMissing);
  const uniqueCount = unique.size;
  const rowCount = nonMissing.length;
  if (uniqueCount <= Math.floor(rowCount * 0.5) && uniqueCount <= 1000) {
    return finish(
      name,
      "Categorical",
      "Categorical",
      "categorical_cardinality",
      nonMissing,
    );
  }

  return finish(name, "Text", "Text", "text_fallback", nonMissing);
}

function finish(
  name: string,
  storedType: StoredColumnType,
  inferenceLabel: InferenceLabel,
  rule: string,
  nonMissing: string[],
): InferenceResult {
  // Integer columns are flagged by name only: an all-unique integer column is
  // very often a real measurement (a count, a year, a price in cents).
  // Text columns are flagged by name or when every value is unique.
  const identifierLike =
    isIdentifierName(name) || (storedType === "Text" && allUnique(nonMissing));
  return { storedType, inferenceLabel, rule, identifierLike };
}

function isIdentifierName(name: string): boolean {
  const lower = name.toLowerCase();
  return (
    lower === "id" ||
    lower === "uuid" ||
    lower === "guid" ||
    lower.endsWith("_id")
  );
}

function allUnique(values: string[]): boolean {
  return new Set(values).size === values.length && values.length > 0;
}
