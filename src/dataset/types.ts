/** Canonical columnar dataset types. Dense columns only. Numeric is inference-only, never stored. */

export type StoredColumnType =
  | "Integer"
  | "Float"
  | "Boolean"
  | "Categorical"
  | "Text"
  | "Date"
  | "Datetime";

export type InferenceLabel = StoredColumnType | "Numeric";

export interface ColumnMeta {
  /** Stable column id (immutable for the column lifetime). */
  id: string;
  /** Display name. */
  name: string;
  storedType: StoredColumnType;
  /** Import-time inference label when it differed from storedType. */
  inferenceLabel?: InferenceLabel;
  /** True when the identifier-like rule fired; never auto-deleted. */
  identifierLike: boolean;
  /** Category order for Categorical columns. */
  categories?: string[];
  /** Prefix/suffix stripped at import ("€", "%", " kg"): kept as display unit. */
  numericAffix?: { prefix: string; suffix: string };
}

/**
 * Columnar storage: one typed array / string array per column plus a validity
 * mask. Missing is distinct from NaN/Inf/empty-string.
 */
export interface ColumnData {
  meta: ColumnMeta;
  /** Parallel to values; false ⇒ missing. */
  valid: boolean[];
  /**
   * Payload by stored type:
   * - Integer: bigint[] (exact i64)
   * - Float: number[] (binary64; Inf allowed, NaN not used for missing)
   * - Boolean: boolean[]
   * - Categorical / Text: string[]
   * - Date: string[] ISO dates YYYY-MM-DD
   * - Datetime: { epochMs: number; offsetMinutes: number | null; naive: boolean }[]
   */
  values:
    | bigint[]
    | number[]
    | boolean[]
    | string[]
    | DatetimeValue[];
}

export interface DatetimeValue {
  epochMs: number;
  offsetMinutes: number | null;
  naive: boolean;
}

export interface CanonicalDataset {
  /** Stable dataset id. */
  id: string;
  /** Incremented on every committed transformation. */
  version: number;
  /** SHA-256 hex fingerprint of column ids, types, row ids, and values. */
  fingerprint: string;
  /** Parent fingerprint after a transform; null for imports. */
  parentFingerprint: string | null;
  /** Stable row ids `r000…001` in original order. */
  rowIds: string[];
  /**
   * Contributing source row ids for derived rows (join / group-by).
   * Parallel to `rowIds` when present.
   */
  rowProvenance?: string[];
  columns: ColumnData[];
}

/** A whole number that a decimal number would round: beyond ±9,007,199,254,740,991 (16 digits). */
export const isLong = (v: bigint): boolean => !Number.isSafeInteger(Number(v));

export const holdsLong = (c: ColumnData): boolean => c.meta.storedType === "Integer" && c.values.some((v, i) => c.valid[i] && typeof v === "bigint" && isLong(v));

/** What to do with a column of such numbers, for an operation that calculates with decimal numbers. */
export const longNumbers = (column: string): string =>
  `Column "${column}" holds whole numbers of more than 15 digits, which a calculation would round. For identifiers, cast the column to Text; to accept the rounding, cast it to Float.`;

export function formatRowId(indexFromZero: number): string {
  const n = indexFromZero + 1;
  return `r${String(n).padStart(9, "0")}`;
}
