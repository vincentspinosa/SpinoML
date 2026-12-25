/**
 * Personal / factory settings and F-32 / F-33 resource estimates.
 * Thresholds are locked by the decision register — factory values are not invented.
 */

import type { CanonicalDataset, ColumnData, StoredColumnType } from "../dataset/types";

/** F-14 / factory matrix: SpinoML factory seed is integer 0. */
export const FACTORY_SEED = 0n;

/** F-32: warn when estimated working memory exceeds this many bytes. */
export const FACTORY_MEMORY_WARN_BYTES = 512 * 1024 * 1024;

/** F-32: warn when rows × numeric columns exceeds this product. */
export const FACTORY_CELL_WARN_PRODUCT = 20_000_000;

export const AVAILABLE_LOCALES = ["en"] as const;
export type AvailableLocale = (typeof AVAILABLE_LOCALES)[number];

export interface ResourceThresholds {
  memoryWarnBytes: number;
  cellWarnProduct: number;
}

export interface SettingsState {
  /** Personal default seed (factory 0). Used when an estimator seed is unset. */
  defaultSeed: bigint;
  locale: AvailableLocale;
  thresholds: ResourceThresholds;
}

export function createSettingsState(): SettingsState {
  return {
    defaultSeed: FACTORY_SEED,
    locale: "en",
    thresholds: {
      memoryWarnBytes: FACTORY_MEMORY_WARN_BYTES,
      cellWarnProduct: FACTORY_CELL_WARN_PRODUCT,
    },
  };
}

export function resetThresholdsToFactory(state: SettingsState): void {
  state.thresholds.memoryWarnBytes = FACTORY_MEMORY_WARN_BYTES;
  state.thresholds.cellWarnProduct = FACTORY_CELL_WARN_PRODUCT;
}

export function resetSeedToFactory(state: SettingsState): void {
  state.defaultSeed = FACTORY_SEED;
}

/** Storage width in bytes for one cell of a stored type (F-33). */
export function storageWidthBytes(storedType: StoredColumnType): number {
  switch (storedType) {
    case "Integer":
      return 8;
    case "Float":
      return 8;
    case "Boolean":
      return 1;
    case "Categorical":
    case "Text":
    case "Date":
      // Variable-width payloads are measured per row; this is the fixed tag width.
      return 0;
    case "Datetime":
      return 16; // epochMs f64 + offsetMinutes i32 + naive flag padding
    default:
      return 0;
  }
}

function utf8Bytes(s: string): number {
  return new TextEncoder().encode(s).byteLength;
}

/**
 * F-33 column payload bytes: storage width × rows for fixed-width types;
 * UTF-8 lengths for text-like present cells.
 */
export function columnPayloadBytes(col: ColumnData, rowCount: number): number {
  const width = storageWidthBytes(col.meta.storedType);
  if (width > 0) return width * rowCount;

  let sum = 0;
  for (let i = 0; i < rowCount; i++) {
    if (!col.valid[i]) continue;
    const v = col.values[i];
    if (typeof v === "string") sum += utf8Bytes(v);
    else if (v && typeof v === "object" && "epochMs" in (v as object)) {
      sum += 16;
    }
  }
  return sum;
}

/** Validity bitset size: ceil(rows/8), then round up to 8-byte alignment (F-33). */
export function validityBitsetBytes(rowCount: number): number {
  const bits = Math.ceil(rowCount / 8);
  return Math.ceil(bits / 8) * 8;
}

export interface MemoryEstimate {
  /** Total estimated bytes (payload + validity + workspace). */
  bytes: number;
  payloadBytes: number;
  validityBytes: number;
  workspaceBytes: number;
  rowCount: number;
  columnCount: number;
  numericColumnCount: number;
  cellProduct: number;
}

/**
 * F-33 memory estimate. `workspaceBytes` is declared by the caller/operation
 * (0 when estimating the dataset alone). Label the result as an estimate in UI.
 */
export function estimateMemoryBytes(
  ds: CanonicalDataset,
  workspaceBytes = 0,
): MemoryEstimate {
  const rowCount = ds.rowIds.length;
  let payloadBytes = 0;
  let validityBytes = 0;
  let numericColumnCount = 0;
  for (const col of ds.columns) {
    payloadBytes += columnPayloadBytes(col, rowCount);
    validityBytes += validityBitsetBytes(rowCount);
    if (
      col.meta.storedType === "Float" ||
      col.meta.storedType === "Integer" ||
      col.meta.storedType === "Boolean"
    ) {
      numericColumnCount++;
    }
  }
  return {
    bytes: payloadBytes + validityBytes + workspaceBytes,
    payloadBytes,
    validityBytes,
    workspaceBytes,
    rowCount,
    columnCount: ds.columns.length,
    numericColumnCount,
    cellProduct: rowCount * numericColumnCount,
  };
}

export interface ResourceWarning {
  memory: boolean;
  cells: boolean;
  estimate: MemoryEstimate;
}

/** F-32: warning only — never blocks a scientifically valid operation. */
export function evaluateResourceWarning(
  ds: CanonicalDataset,
  thresholds: ResourceThresholds,
  workspaceBytes = 0,
): ResourceWarning {
  const estimate = estimateMemoryBytes(ds, workspaceBytes);
  return {
    memory: estimate.bytes > thresholds.memoryWarnBytes,
    cells: estimate.cellProduct > thresholds.cellWarnProduct,
    estimate,
  };
}

export function formatMiB(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(2);
}
