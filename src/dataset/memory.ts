/** The memory that a dataset takes (an estimate), and the sizes above which a training warns. */

import type { CanonicalDataset, ColumnData } from "./types";

/** A training warns above this number of bytes. */
export const WARN_BYTES = 512 * 1024 * 1024;

/** A training warns above this number of values (rows × numeric columns). */
export const WARN_CELLS = 20_000_000;

/** Bytes of one value: 8 for a number, 1 for a boolean, 16 for a date and time; null: a text, whose length counts. */
const CELL_BYTES: Partial<Record<ColumnData["meta"]["storedType"], number>> = { Integer: 8, Float: 8, Boolean: 1, Datetime: 16 };

/** Bytes of the values of a column (for the texts, the UTF-8 length of the cells that are present). */
export function columnBytes(col: ColumnData, rows: number): number {
  const width = CELL_BYTES[col.meta.storedType];
  if (width) return width * rows;
  const utf8 = new TextEncoder();
  let sum = 0;
  for (let i = 0; i < rows; i++) if (col.valid[i]) sum += utf8.encode(String(col.values[i])).byteLength;
  return sum;
}

/** Bytes that say which cells of a column are present: one bit for each row, by 8 bytes. */
export const validityBytes = (rows: number): number => Math.ceil(rows / 64) * 8;

/** `cells`: rows × numeric columns. */
export function datasetSize(ds: CanonicalDataset): { bytes: number; cells: number } {
  const rows = ds.rowIds.length;
  const numeric = ds.columns.filter((c) => ["Integer", "Float", "Boolean"].includes(c.meta.storedType)).length;
  return { bytes: ds.columns.reduce((sum, c) => sum + columnBytes(c, rows) + validityBytes(rows), 0), cells: rows * numeric };
}

/**
 * The memory that the lists of a dataset take in a program, with its equal values kept once (dataset/compact.ts):
 * 8 bytes for each cell and for the list of present cells, and the values that a list points to.
 */
export function listBytes(ds: CanonicalDataset): number {
  const rows = ds.rowIds.length;
  let bytes = 48 * rows;
  const counted = new Set<unknown>();
  for (const { valid, values, meta } of ds.columns) {
    for (const list of [valid, values]) if (!counted.has(list)) bytes += 8 * rows;
    if (!counted.has(values)) {
      if (meta.storedType === "Datetime") bytes += 72 * rows;
      else if (meta.storedType !== "Float" && meta.storedType !== "Boolean") for (const v of new Set<unknown>(values)) bytes += typeof v === "string" ? 24 + v.length : 24;
    }
    counted.add(valid).add(values);
  }
  return bytes;
}
