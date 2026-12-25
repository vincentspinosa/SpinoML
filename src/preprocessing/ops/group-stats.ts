/**
 * Row-aligned group statistics (P-17 / P-18).
 * Writes a per-row value aligned to the original rows; does not collapse.
 * Ops: count, mean, sum, min, max, median (type-7), sample std (ddof=1).
 */

import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import {
  apiMax,
  apiMean,
  apiMedian,
  apiMin,
  apiSampleStd,
  apiSum,
} from "./agg-wasm";
import {
  compositeKey,
  nextColumnId,
  requireColumns,
  toFloatList,
} from "./helpers";

export type GroupStatOp =
  | "count"
  | "sum"
  | "mean"
  | "median"
  | "min"
  | "max"
  | "std";

export interface GroupStatSpec {
  column: string;
  op: GroupStatOp;
  as?: string;
}

export interface GroupStatsOptions {
  keys: string[];
  stats: GroupStatSpec[];
  /** When true, rows with missing keys get missing outputs (default). */
  missingKeysAsMissing?: boolean;
}

export async function addRowAlignedGroupStats(
  ds: CanonicalDataset,
  options: GroupStatsOptions,
  exports: EngineExports,
): Promise<CanonicalDataset> {
  if (!options.keys.length) {
    throw new Error("Row-aligned group stats require explicit keys (P-18)");
  }
  if (!options.stats.length) {
    throw new Error("Row-aligned group stats require at least one statistic");
  }
  const keyCols = requireColumns(ds, options.keys);
  const n = ds.rowIds.length;

  const groups = new Map<string, number[]>();
  const rowKey: (string | null)[] = [];
  for (let r = 0; r < n; r++) {
    const k = compositeKey(keyCols, r);
    rowKey.push(k);
    if (k === null) continue;
    const list = groups.get(k) ?? [];
    list.push(r);
    groups.set(k, list);
  }

  const newCols: ColumnData[] = [];
  const usedIds = new Set(ds.columns.map((c) => c.meta.id));
  const allocId = (): string => {
    let id = nextColumnId(
      { columns: [...ds.columns, ...newCols] } as CanonicalDataset,
      "gs",
    );
    while (usedIds.has(id)) {
      id = `${id}_x`;
    }
    usedIds.add(id);
    return id;
  };

  for (const spec of options.stats) {
    const name =
      spec.as ??
      `${spec.column}_${spec.op}_by_${options.keys.join("_")}`;
    const id = allocId();

    if (spec.op === "count" && (spec.column === "*" || spec.column === "")) {
      const values: number[] = [];
      const valid: boolean[] = [];
      for (let r = 0; r < n; r++) {
        const k = rowKey[r] ?? null;
        if (k === null) {
          values.push(0);
          valid.push(false);
          continue;
        }
        values.push(groups.get(k)!.length);
        valid.push(true);
      }
      newCols.push({
        meta: {
          id,
          name,
          storedType: "Float",
          identifierLike: false,
        },
        valid,
        values,
      });
      continue;
    }

    const src = requireColumns(ds, [spec.column])[0]!;
    const groupValue = new Map<string, number | null>();
    for (const [k, rows] of groups) {
      if (spec.op === "count") {
        let c = 0;
        for (const r of rows) if (src.valid[r]) c++;
        groupValue.set(k, c);
        continue;
      }
      const op = spec.op;
      const { values, valid } = toFloatList(src, rows);
      const finite: number[] = [];
      for (let i = 0; i < values.length; i++) {
        if (valid[i] && Number.isFinite(values[i]!)) finite.push(values[i]!);
      }
      if (finite.length === 0) {
        groupValue.set(k, null);
        continue;
      }
      try {
        let v: number;
        if (op === "sum") v = apiSum(exports, finite);
        else if (op === "mean") v = apiMean(exports, finite);
        else if (op === "median") v = apiMedian(exports, finite);
        else if (op === "min") v = apiMin(exports, finite);
        else if (op === "max") v = apiMax(exports, finite);
        else if (op === "std") {
          if (finite.length < 2) {
            groupValue.set(k, null);
            continue;
          }
          v = apiSampleStd(exports, finite);
        } else {
          const _e: never = op;
          throw new Error(`Unknown group stat: ${_e}`);
        }
        groupValue.set(k, v);
      } catch {
        groupValue.set(k, null);
      }
    }

    const values: number[] = [];
    const valid: boolean[] = [];
    for (let r = 0; r < n; r++) {
      const k = rowKey[r] ?? null;
      if (k === null) {
        values.push(0);
        valid.push(false);
        continue;
      }
      const v = groupValue.get(k);
      if (v === null || v === undefined) {
        values.push(0);
        valid.push(false);
      } else {
        values.push(v);
        valid.push(true);
      }
    }
    newCols.push({
      meta: {
        id,
        name,
        storedType: "Float",
        identifierLike: false,
      },
      valid,
      values,
    });
  }

  return createDataset({
    id: ds.id,
    columns: [...ds.columns, ...newCols],
    rowCount: n,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds: ds.rowIds,
    ...(ds.rowProvenance ? { rowProvenance: ds.rowProvenance } : {}),
  });
}
