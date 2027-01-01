/**
 * Collapsing group-by with explicit keys and aggregations.
 * Aggregations: count, sum, mean, median (type-7), min, max, sample std (ddof=1).
 * Rows with any missing key are dropped by default (explicit option).
 * Numeric reductions require a Wasm engine handle.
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
  apiSampleVar,
  apiSum,
  sortedQuantile,
} from "./agg-wasm";
import {
  cloneCell,
  compositeKey,
  emptyColumnLike,
  keyPart,
  newRowIds,
  requireColumns,
  toFloatList,
} from "./helpers";

export type AggOp =
  | "count"
  | "sum"
  | "mean"
  | "median"
  | "min"
  | "max"
  | "std"
  | "var"
  | "first"
  | "last"
  | "nunique"
  | "quantile"
  | "mode";

export interface GroupByAgg {
  column: string;
  op: AggOp;
  as?: string;
  /** quantile level in [0, 1] (op "quantile"). */
  q?: number;
}

export interface GroupByOptions {
  keys: string[];
  aggregations: GroupByAgg[];
  dropMissingKeys?: boolean;
}

export interface GroupByResult {
  dataset: CanonicalDataset;
  droppedMissingKeyRows: number;
}

export async function groupByAggregate(
  ds: CanonicalDataset,
  options: GroupByOptions,
  exports: EngineExports,
): Promise<GroupByResult> {
  if (!options.keys.length) throw new Error("group-by requires explicit keys");
  if (!options.aggregations.length) {
    throw new Error("group-by requires explicit aggregations");
  }
  const dropMissing = options.dropMissingKeys ?? true;
  const keyCols = requireColumns(ds, options.keys);

  const groups = new Map<string, number[]>();
  let dropped = 0;
  for (let r = 0; r < ds.rowIds.length; r++) {
    const k = compositeKey(keyCols, r);
    if (k === null) {
      if (dropMissing) {
        dropped++;
        continue;
      }
      throw new Error(
        "Missing group-by keys are not grouped unless dropMissingKeys is true",
      );
    }
    const list = groups.get(k) ?? [];
    list.push(r);
    groups.set(k, list);
  }

  const orderedKeys: string[] = [];
  const seen = new Set<string>();
  for (let r = 0; r < ds.rowIds.length; r++) {
    const k = compositeKey(keyCols, r);
    if (k === null) continue;
    if (!seen.has(k)) {
      seen.add(k);
      orderedKeys.push(k);
    }
  }

  const n = orderedKeys.length;
  const outCols: ColumnData[] = [];

  for (const kc of keyCols) {
    const col = emptyColumnLike({ ...kc.meta, id: `gk_${kc.meta.id}` }, n);
    for (let gi = 0; gi < n; gi++) {
      const rows = groups.get(orderedKeys[gi]!)!;
      const cell = cloneCell(kc, rows[0]!);
      col.valid[gi] = cell.valid;
      (col.values as unknown[])[gi] = cell.value;
    }
    outCols.push(col);
  }

  for (const agg of options.aggregations) {
    const name = agg.as ?? (agg.column === "*" ? `count` : `${agg.column}_${agg.op}`);

    if (agg.op === "count" && (agg.column === "*" || agg.column === "")) {
      outCols.push({
        meta: {
          id: `ga_${outCols.length}`,
          name,
          storedType: "Integer",
          identifierLike: false,
        },
        valid: Array.from({ length: n }, () => true),
        values: orderedKeys.map((k) => BigInt(groups.get(k)!.length)),
      });
      continue;
    }

    const src = requireColumns(ds, [agg.column])[0]!;
    if (agg.op === "count") {
      outCols.push({
        meta: {
          id: `ga_${outCols.length}`,
          name,
          storedType: "Integer",
          identifierLike: false,
        },
        valid: Array.from({ length: n }, () => true),
        values: orderedKeys.map((k) =>
          BigInt(groups.get(k)!.filter((r) => src.valid[r]).length),
        ),
      });
      continue;
    }

    const ofWhole = (agg.op === "min" || agg.op === "max") && src.meta.storedType === "Integer";
    if (agg.op === "first" || agg.op === "last" || agg.op === "mode" || ofWhole) {
      // One of the values, in the type of the column (as pandas, which skips the missing ones too): a whole number keeps all its digits.
      const col = emptyColumnLike({ ...src.meta, id: `ga_${outCols.length}`, name, identifierLike: false }, n);
      for (let gi = 0; gi < n; gi++) {
        const rows = groups.get(orderedKeys[gi]!)!.filter((r) => src.valid[r]);
        if (!rows.length) continue;
        let pick = agg.op === "first" ? rows[0]! : rows[rows.length - 1]!;
        if (ofWhole) pick = rows.reduce((a, b) => ((agg.op === "min" ? src.values[b]! < src.values[a]! : src.values[b]! > src.values[a]!) ? b : a));
        if (agg.op === "mode") {
          const cnt = new Map<string, { n: number; row: number }>();
          for (const r of rows) {
            const key = (keyPart(src, r) as { text: string }).text;
            const e = cnt.get(key) ?? { n: 0, row: r };
            e.n++;
            cnt.set(key, e);
          }
          // Ties → the smallest value, as pandas (Series.mode() is sorted): numbers by value, text by
          // code point, booleans false < true, datetimes by instant (comparing the text of numbers is wrong:
          // "-1" < "-2").
          const ord = (r: number): number | bigint | string => {
            const v = src.values[r] as unknown;
            return typeof v === "bigint" || typeof v === "number" ? v : typeof v === "boolean" ? (v ? 1 : 0) : v && typeof v === "object" && "epochMs" in v ? (v as { epochMs: number }).epochMs : String(v);
          };
          const less = (a: number, b: number): boolean => {
            const x = ord(a), y = ord(b);
            return typeof x === "string" || typeof y === "string" ? String(x) < String(y) : x < y;
          };
          let best: { key: string; n: number; row: number } | null = null;
          for (const [key, e] of cnt) {
            if (!best || e.n > best.n || (e.n === best.n && less(e.row, best.row))) best = { key, ...e };
          }
          pick = best!.row;
        }
        const cell = cloneCell(src, pick);
        col.valid[gi] = cell.valid;
        (col.values as unknown[])[gi] = cell.value;
      }
      outCols.push(col);
      continue;
    }
    if (agg.op === "nunique") {
      outCols.push({
        meta: { id: `ga_${outCols.length}`, name, storedType: "Integer", identifierLike: false },
        valid: Array.from({ length: n }, () => true),
        values: orderedKeys.map((k) => BigInt(new Set(groups.get(k)!.filter((r) => src.valid[r]).map((r) => (keyPart(src, r) as { text: string }).text)).size)),
      });
      continue;
    }

    const outValues: number[] = [];
    const outValid: boolean[] = [];
    for (const k of orderedKeys) {
      const rows = groups.get(k)!;
      const { values, valid } = toFloatList(src, rows);
      const finite = values.filter((v, i) => valid[i] && Number.isFinite(v));
      if (finite.length === 0) {
        // The sum of no values is 0 (pandas, and "Row aggregates"); every other statistic is missing.
        outValues.push(0);
        outValid.push(agg.op === "sum");
        continue;
      }
      if ((agg.op === "std" || agg.op === "var") && finite.length < 2) {
        outValues.push(0);
        outValid.push(false);
        continue;
      }
      let result: number;
      switch (agg.op) {
        case "sum":
          result = apiSum(exports, finite);
          break;
        case "mean":
          result = apiMean(exports, finite);
          break;
        case "median":
          result = apiMedian(exports, finite);
          break;
        case "min":
          result = apiMin(exports, finite);
          break;
        case "max":
          result = apiMax(exports, finite);
          break;
        case "std":
          result = apiSampleStd(exports, finite);
          break;
        case "var":
          result = apiSampleVar(exports, finite);
          break;
        case "quantile": {
          const q = agg.q ?? 0.5;
          if (!(q >= 0 && q <= 1)) throw new Error("quantile level must be in [0, 1]");
          result = sortedQuantile(exports, finite, q);
          break;
        }
        default:
          throw new Error(`Unknown aggregation ${agg.op as string}`);
      }
      outValues.push(result);
      outValid.push(true);
    }

    outCols.push({
      meta: {
        id: `ga_${outCols.length}`,
        name,
        storedType: "Float",
        identifierLike: false,
      },
      valid: outValid,
      values: outValues,
    });
  }

  const rowIds = newRowIds(n);
  const rowProvenance = orderedKeys.map((k) =>
    groups
      .get(k)!
      .map((r) => `${ds.id}:${ds.rowIds[r]}`)
      .join("+"),
  );

  const dataset = await createDataset({
    id: `${ds.id}__groupby`,
    columns: outCols,
    rowCount: n,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds,
    rowProvenance,
  });

  return { dataset, droppedMissingKeyRows: dropped };
}
