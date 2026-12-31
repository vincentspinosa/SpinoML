/** Shared by the operations that join, stack, group and sort rows. */

import type { CanonicalDataset, ColumnData, StoredColumnType } from "../../dataset/types";
import { formatRowId } from "../../dataset/types";

/** Key cell for joins/group-by: missing never equals a present value; missing≠missing for joins. */
export function keyPart(
  col: ColumnData,
  row: number,
): { missing: true } | { missing: false; text: string } {
  if (!col.valid[row]) return { missing: true };
  const v = col.values[row];
  if (typeof v === "bigint") return { missing: false, text: `i:${v.toString()}` };
  if (typeof v === "number") return { missing: false, text: `f:${Object.is(v, -0) ? "-0" : String(v)}` };
  if (typeof v === "boolean") return { missing: false, text: `b:${v ? 1 : 0}` };
  if (typeof v === "string") return { missing: false, text: `s:${v}` };
  return {
    missing: false,
    text: `d:${(v as { epochMs: number }).epochMs}:${(v as { offsetMinutes: number | null }).offsetMinutes}:${(v as { naive: boolean }).naive ? 1 : 0}`,
  };
}

export function compositeKey(
  cols: ColumnData[],
  row: number,
): string | null {
  const parts: string[] = [];
  for (const col of cols) {
    const p = keyPart(col, row);
    if (p.missing) return null; // join/group keys with missing: no match / own null-group policy
    parts.push(`${col.meta.id}=${p.text}`);
  }
  return parts.join("|");
}

export function requireColumns(
  ds: CanonicalDataset,
  namesOrIds: string[],
): ColumnData[] {
  return namesOrIds.map((ref) => {
    const col =
      ds.columns.find((c) => c.meta.id === ref) ??
      ds.columns.find((c) => c.meta.name === ref);
    if (!col) throw new Error(`Unknown column: ${ref}`);
    return col;
  });
}

export function cloneCell(
  col: ColumnData,
  row: number,
): { valid: boolean; value: ColumnData["values"][number] } {
  if (!col.valid[row]) {
    return { valid: false, value: placeholder(col.meta.storedType) };
  }
  return { valid: true, value: col.values[row]! };
}

export function placeholder(t: StoredColumnType): ColumnData["values"][number] {
  switch (t) {
    case "Integer":
      return 0n;
    case "Float":
      return 0;
    case "Boolean":
      return false;
    case "Datetime":
      return { epochMs: 0, offsetMinutes: null, naive: true };
    default:
      return "";
  }
}

export function emptyColumnLike(
  meta: ColumnData["meta"],
  n: number,
): ColumnData {
  const nextMeta = { ...meta };
  if (meta.categories) nextMeta.categories = [...meta.categories];
  return {
    meta: nextMeta,
    valid: Array.from({ length: n }, () => false),
    values: Array.from({ length: n }, () =>
      placeholder(meta.storedType),
    ) as ColumnData["values"],
  };
}

export function newRowIds(count: number, startFrom = 0): string[] {
  return Array.from({ length: count }, (_, i) => formatRowId(startFrom + i));
}

export function toFloatList(
  col: ColumnData,
  rows: number[],
): { values: number[]; valid: boolean[] } {
  const values: number[] = [];
  const valid: boolean[] = [];
  for (const r of rows) {
    if (!col.valid[r]) {
      values.push(0);
      valid.push(false);
      continue;
    }
    const v = col.values[r];
    if (typeof v === "number") {
      values.push(v);
      valid.push(Number.isFinite(v) || v === Infinity || v === -Infinity);
    } else if (typeof v === "bigint") {
      values.push(Number(v));
      valid.push(true);
    } else if (typeof v === "boolean") {
      values.push(v ? 1 : 0);
      valid.push(true);
    } else {
      throw new Error(
        `Aggregation requires numeric column; got ${col.meta.storedType} (${col.meta.name})`,
      );
    }
  }
  return { values, valid };
}

/** Unicode code-point order (pandas / Python `str` order), locale-independent. */
export function compareCodePoints(a: string, b: string): number {
  if (a === b) return 0;
  const ia = a[Symbol.iterator]();
  const ib = b[Symbol.iterator]();
  for (;;) {
    const ca = ia.next();
    const cb = ib.next();
    if (ca.done) return cb.done ? 0 : -1;
    if (cb.done) return 1;
    const pa = ca.value.codePointAt(0)!;
    const pb = cb.value.codePointAt(0)!;
    if (pa !== pb) return pa < pb ? -1 : 1;
  }
}
