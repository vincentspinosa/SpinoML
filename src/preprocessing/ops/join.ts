/**
 * Inner / left / right / full joins on user-selected keys with row provenance.
 * Missing key values never match (including missing↔missing).
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import {
  cloneCell,
  compositeKey,
  emptyColumnLike,
  newRowIds,
  requireColumns,
} from "./helpers";

export type JoinHow = "inner" | "left" | "right" | "full";

export interface JoinOptions {
  how: JoinHow;
  leftKeys: string[];
  rightKeys: string[];
  suffixes?: [string, string];
}

export async function joinDatasets(
  left: CanonicalDataset,
  right: CanonicalDataset,
  options: JoinOptions,
): Promise<CanonicalDataset> {
  if (options.leftKeys.length === 0) {
    throw new Error("Join requires at least one key column");
  }
  if (options.leftKeys.length !== options.rightKeys.length) {
    throw new Error("leftKeys and rightKeys must have the same length");
  }
  const [sufL, sufR] = options.suffixes ?? ["_x", "_y"];
  const leftKeyCols = requireColumns(left, options.leftKeys);
  const rightKeyCols = requireColumns(right, options.rightKeys);
  const leftKeyIds = new Set(leftKeyCols.map((c) => c.meta.id));
  const rightKeyIds = new Set(rightKeyCols.map((c) => c.meta.id));

  const rightIndex = new Map<string, number[]>();
  for (let r = 0; r < right.rowIds.length; r++) {
    const k = compositeKey(rightKeyCols, r);
    if (k === null) continue;
    const list = rightIndex.get(k) ?? [];
    list.push(r);
    rightIndex.set(k, list);
  }

  type Pair = { left: number | null; right: number | null };
  const pairs: Pair[] = [];
  const matchedRight = new Set<number>();

  for (let li = 0; li < left.rowIds.length; li++) {
    const k = compositeKey(leftKeyCols, li);
    if (k === null) {
      if (options.how === "left" || options.how === "full") {
        pairs.push({ left: li, right: null });
      }
      continue;
    }
    const rights = rightIndex.get(k);
    if (rights?.length) {
      for (const ri of rights) {
        pairs.push({ left: li, right: ri });
        matchedRight.add(ri);
      }
    } else if (options.how === "left" || options.how === "full") {
      pairs.push({ left: li, right: null });
    }
  }

  if (options.how === "right" || options.how === "full") {
    for (let ri = 0; ri < right.rowIds.length; ri++) {
      if (matchedRight.has(ri)) continue;
      // Unmatched right row (missing key or no left match).
      pairs.push({ left: null, right: ri });
    }
  }

  if (options.how === "inner" && pairs.length === 0) {
    // empty join is valid
  }

  const leftNonKey = left.columns.filter((c) => !leftKeyIds.has(c.meta.id));
  const rightNonKey = right.columns.filter((c) => !rightKeyIds.has(c.meta.id));
  const leftNames = new Set(
    [...leftKeyCols, ...leftNonKey].map((c) => c.meta.name),
  );
  const rightNonKeyNames = new Set(rightNonKey.map((c) => c.meta.name));

  const renameLeft = (name: string): string =>
    rightNonKeyNames.has(name) ? `${name}${sufL}` : name;
  const renameRight = (name: string): string =>
    leftNames.has(name) ? `${name}${sufR}` : name;

  const n = pairs.length;
  const outCols: ColumnData[] = [];

  for (let ki = 0; ki < leftKeyCols.length; ki++) {
    const lk = leftKeyCols[ki]!;
    const rk = rightKeyCols[ki]!;
    const col = emptyColumnLike(
      {
        ...lk.meta,
        id: `jkey${String(ki + 1).padStart(3, "0")}`,
        name: lk.meta.name,
      },
      n,
    );
    for (let i = 0; i < n; i++) {
      const p = pairs[i]!;
      if (p.left !== null) {
        const cell = cloneCell(lk, p.left);
        col.valid[i] = cell.valid;
        (col.values as unknown[])[i] = cell.value;
      } else if (p.right !== null) {
        const cell = cloneCell(rk, p.right);
        col.valid[i] = cell.valid;
        (col.values as unknown[])[i] = cell.value;
      }
    }
    outCols.push(col);
  }

  for (const src of leftNonKey) {
    const col = emptyColumnLike(
      {
        ...src.meta,
        id: `jl_${src.meta.id}`,
        name: renameLeft(src.meta.name),
      },
      n,
    );
    for (let i = 0; i < n; i++) {
      const p = pairs[i]!;
      if (p.left === null) continue;
      const cell = cloneCell(src, p.left);
      col.valid[i] = cell.valid;
      (col.values as unknown[])[i] = cell.value;
    }
    outCols.push(col);
  }

  for (const src of rightNonKey) {
    const col = emptyColumnLike(
      {
        ...src.meta,
        id: `jr_${src.meta.id}`,
        name: renameRight(src.meta.name),
      },
      n,
    );
    for (let i = 0; i < n; i++) {
      const p = pairs[i]!;
      if (p.right === null) continue;
      const cell = cloneCell(src, p.right);
      col.valid[i] = cell.valid;
      (col.values as unknown[])[i] = cell.value;
    }
    outCols.push(col);
  }

  const rowProvenance = pairs.map((p) => {
    const parts: string[] = [];
    if (p.left !== null) parts.push(`${left.id}:${left.rowIds[p.left]}`);
    if (p.right !== null) parts.push(`${right.id}:${right.rowIds[p.right]}`);
    return parts.join("+");
  });

  return createDataset({
    id: `${left.id}__join__${right.id}`,
    columns: outCols,
    rowCount: n,
    parentFingerprint: left.fingerprint,
    version: 1,
    rowIds: newRowIds(n),
    rowProvenance,
  });
}
