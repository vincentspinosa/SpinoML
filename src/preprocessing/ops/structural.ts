/**
 * Deterministic columnar structural operations (F-35 / P-07 / P-12).
 * These do not invent statistics; numeric kernels stay in Wasm.
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { FACTORY_MISSING_REMOVE_PROPORTION } from "../import/defaults";
import { oneHotEncode as oneHotEncodeCore } from "../encoding/onehot";

async function bump(
  parent: CanonicalDataset,
  columns: ColumnData[],
  rowIds: string[],
): Promise<CanonicalDataset> {
  return createDataset({
    id: parent.id,
    columns,
    rowCount: rowIds.length,
    parentFingerprint: parent.fingerprint,
    version: parent.version + 1,
    rowIds,
  });
}

export async function renameColumn(
  ds: CanonicalDataset,
  columnId: string,
  newName: string,
): Promise<CanonicalDataset> {
  const columns = ds.columns.map((c) =>
    c.meta.id === columnId
      ? { ...c, meta: { ...c.meta, name: newName } }
      : c,
  );
  return bump(ds, columns, ds.rowIds);
}

export async function deleteColumns(
  ds: CanonicalDataset,
  columnIds: string[],
): Promise<CanonicalDataset> {
  const drop = new Set(columnIds);
  const columns = ds.columns.filter((c) => !drop.has(c.meta.id));
  return bump(ds, columns, ds.rowIds);
}

export async function reorderColumns(
  ds: CanonicalDataset,
  orderedIds: string[],
): Promise<CanonicalDataset> {
  const map = new Map(ds.columns.map((c) => [c.meta.id, c]));
  const columns: ColumnData[] = [];
  for (const id of orderedIds) {
    const col = map.get(id);
    if (!col) throw new Error(`Unknown column id: ${id}`);
    columns.push(col);
  }
  if (columns.length !== ds.columns.length) {
    throw new Error("reorderColumns must include every column exactly once");
  }
  return bump(ds, columns, ds.rowIds);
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

/**
 * Stable multi-key sort. Missing values sort last in both directions (P-07).
 * keys[0] is the primary key, keys[1] breaks its ties, and so on
 * (pandas `sort_values(by=[...])`). Text compares by Unicode code point, so the
 * order does not depend on the browser locale.
 */
export async function sortRows(
  ds: CanonicalDataset,
  keys: Array<{ columnId: string; ascending: boolean }>,
): Promise<CanonicalDataset> {
  const indices = Array.from({ length: ds.rowIds.length }, (_, i) => i);
  const compareOne = (
    a: number,
    b: number,
    columnId: string,
    ascending: boolean,
  ): number => {
    const col = ds.columns.find((c) => c.meta.id === columnId);
    if (!col) throw new Error(`Unknown column id: ${columnId}`);
    const aMissing = !col.valid[a];
    const bMissing = !col.valid[b];
    if (aMissing && bMissing) return 0;
    if (aMissing) return 1; // missing last
    if (bMissing) return -1;
    const av = col.values[a]!;
    const bv = col.values[b]!;
    let cmp = 0;
    if (typeof av === "bigint" && typeof bv === "bigint") {
      cmp = av < bv ? -1 : av > bv ? 1 : 0;
    } else if (typeof av === "number" && typeof bv === "number") {
      cmp = av < bv ? -1 : av > bv ? 1 : 0;
    } else if (typeof av === "boolean" && typeof bv === "boolean") {
      cmp = Number(av) - Number(bv);
    } else {
      cmp = compareCodePoints(String(av), String(bv));
    }
    return ascending ? cmp : -cmp;
  };

  indices.sort((a, b) => {
    for (let k = 0; k < keys.length; k++) {
      const key = keys[k]!;
      const cmp = compareOne(a, b, key.columnId, key.ascending);
      if (cmp !== 0) return cmp;
    }
    // Stable: preserve original order for ties.
    return a - b;
  });

  const rowIds = indices.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: indices.map((i) => col.valid[i]!),
    values: indices.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  return bump(ds, columns, rowIds);
}

export async function dropByMissingProportion(
  ds: CanonicalDataset,
  axis: "row" | "column",
  threshold: number = FACTORY_MISSING_REMOVE_PROPORTION,
): Promise<CanonicalDataset> {
  if (!(threshold >= 0 && threshold <= 1)) {
    throw new Error("Missing-removal threshold must be in [0, 1] (P-12)");
  }
  if (axis === "column") {
    const keep = ds.columns.filter((col) => {
      const missing = col.valid.filter((v) => !v).length;
      const prop = missing / col.valid.length;
      return !(prop > threshold);
    });
    return bump(ds, keep, ds.rowIds);
  }

  const keepIdx: number[] = [];
  for (let r = 0; r < ds.rowIds.length; r++) {
    const missing = ds.columns.filter((c) => !c.valid[r]).length;
    const prop = missing / ds.columns.length;
    if (!(prop > threshold)) keepIdx.push(r);
  }
  const rowIds = keepIdx.map((i) => ds.rowIds[i]!);
  const columns = ds.columns.map((col) => ({
    meta: col.meta,
    valid: keepIdx.map((i) => col.valid[i]!),
    values: keepIdx.map((i) => col.values[i]!) as ColumnData["values"],
  }));
  return bump(ds, columns, rowIds);
}

/**
 * One-hot encode a Categorical column (P-23). Delegates to encoding/onehot.
 * Legacy options map onto unknown/missing/dropFirst policies.
 */
export async function oneHotEncode(
  ds: CanonicalDataset,
  columnId: string,
  options?: {
    explicitMissingCategory?: boolean;
    dropFirst?: boolean;
    unknown?: "error" | "ignore";
    missing?: "error" | "explicit";
  },
): Promise<CanonicalDataset> {
  const result = await oneHotEncodeCore(ds, columnId, {
    dropFirst: options?.dropFirst ?? false,
    unknown: options?.unknown ?? "error",
    missing:
      options?.missing ??
      (options?.explicitMissingCategory ? "explicit" : "error"),
  });
  return result.dataset;
}
