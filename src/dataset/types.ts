/**
 * Canonical columnar dataset types (F-01 … F-09, F-27, F-28).
 * Dense columns only (P-24). Numeric is inference-only, never stored.
 */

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
  /** True when F-11 identifier-like rule fired; never auto-deleted. */
  identifierLike: boolean;
  /** Category order for Categorical columns (F-08). */
  categories?: string[];
  /** Prefix/suffix stripped at import ("€", "%", " kg"): kept as display unit (IMP-13). */
  numericAffix?: { prefix: string; suffix: string };
}

/**
 * Columnar storage: one typed array / string array per column plus a validity
 * mask (F-05). Missing is distinct from NaN/Inf/empty-string.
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
  /** Incremented on every committed transformation (F-27). */
  version: number;
  /** SHA-256 hex fingerprint of column ids, types, row ids, and values. */
  fingerprint: string;
  /** Parent fingerprint after a transform; null for imports. */
  parentFingerprint: string | null;
  /** Stable row ids `r000…001` in original order (F-28). */
  rowIds: string[];
  /**
   * Contributing source row ids for derived rows (join / group-by / pivot).
   * Parallel to `rowIds` when present (F-28).
   */
  rowProvenance?: string[];
  columns: ColumnData[];
}

export function formatRowId(indexFromZero: number): string {
  const n = indexFromZero + 1;
  return `r${String(n).padStart(9, "0")}`;
}
