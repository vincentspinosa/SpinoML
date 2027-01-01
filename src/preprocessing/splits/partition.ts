/**
 * Train/test, train/val/test, temporal, and group splits.
 * Shuffle uses the PRNG "split" stream. Stratification off by factory default.
 */

import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { keyPart } from "../ops/helpers";
import { fisherYatesIndices } from "./prng-shuffle";
import {
  FACTORY_SPLIT_SEED,
  FACTORY_SPLIT_SHUFFLE,
  FACTORY_TRAIN_TEST,
  FACTORY_TRAIN_VAL_TEST,
  type SplitPartition,
  type SplitResult,
} from "./types";

function proportionsOk(parts: number[]): void {
  const s = parts.reduce((a, b) => a + b, 0);
  if (Math.abs(s - 1) > 1e-12) {
    throw new Error(`Split proportions must sum to 1 (got ${s})`);
  }
  if (parts.some((p) => p < 0 || p > 1)) {
    throw new Error("Split proportions must be in [0, 1]");
  }
}

/** p as an exact fraction of its 12-significant-digit decimal (drops binary noise such as 1 − 0.14 − 0.18 = 0.6799999999999999). */
function decimalRational(p: number): [bigint, bigint] {
  const m = /^(-?)(\d+)(?:\.(\d+))?(?:e([+-]\d+))?$/.exec(Math.max(0, p).toPrecision(12))!;
  const frac = m[3] ?? "";
  let num = BigInt((m[2] ?? "0") + frac);
  let den = 10n ** BigInt(frac.length);
  const e = Number(m[4] ?? 0);
  if (e > 0) num *= 10n ** BigInt(e);
  else if (e < 0) den *= 10n ** BigInt(-e);
  return [num, den];
}

/**
 * Partition sizes: largest-remainder apportionment of n over the proportions, in exact integer
 * arithmetic on the proportions read at 12 significant digits: floors first, then the leftover rows to
 * the largest fractional parts, ties to the earlier partition.
 */
function takeSizes(n: number, props: number[]): number[] {
  const N = BigInt(n);
  const parts = props.map((p) => {
    const [num, den] = decimalRational(p);
    const x = num * N;
    return { floor: x / den, rem: x % den, den };
  });
  const sizes = parts.map((q) => Number(q.floor));
  const rem = n - sizes.reduce((a, b) => a + b, 0);
  const order = parts.map((_, i) => i).sort((a, b) => {
    const l = parts[a]!.rem * parts[b]!.den;
    const r = parts[b]!.rem * parts[a]!.den;
    return l === r ? a - b : l > r ? -1 : 1;
  });
  for (let k = 0; k < rem && k < order.length; k++) sizes[order[k]!]!++;
  return sizes;
}

function withRowIds(
  ds: CanonicalDataset,
  partitions: SplitPartition[],
): SplitResult["rowIdsByPartition"] {
  const out: Record<string, string[]> = {};
  for (const p of partitions) {
    out[p.name] = p.rowIndices.map((i) => ds.rowIds[i]!);
  }
  return out;
}

function assembleFromOrder(
  order: number[],
  sizes: number[],
  names: Array<"train" | "validation" | "test">,
): SplitPartition[] {
  const partitions: SplitPartition[] = [];
  let offset = 0;
  for (let i = 0; i < sizes.length; i++) {
    partitions.push({
      name: names[i]!,
      rowIndices: order.slice(offset, offset + sizes[i]!),
    });
    offset += sizes[i]!;
  }
  return partitions;
}

function labelKey(col: ColumnData, row: number): string {
  const p = keyPart(col, row);
  if (p.missing) throw new Error("Stratification target cannot be missing");
  return p.text;
}

function stratifyBlocks(n: number, y: ColumnData): Map<string, number[]> {
  const map = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const k = labelKey(y, i);
    const list = map.get(k) ?? [];
    list.push(i);
    map.set(k, list);
  }
  return map;
}

function requireColumn(ds: CanonicalDataset, ref: string): ColumnData {
  const col =
    ds.columns.find((c) => c.meta.name === ref) ??
    ds.columns.find((c) => c.meta.id === ref);
  if (!col) throw new Error(`Unknown column: ${ref}`);
  return col;
}

function ensureStratifyFeasible(
  ds: CanonicalDataset,
  colName: string,
  nParts: number,
): void {
  const blocks = stratifyBlocks(ds.rowIds.length, requireColumn(ds, colName));
  for (const [label, rows] of blocks) {
    if (rows.length < nParts) {
      throw new Error(
        `Class "${label}" has ${rows.length} rows but ${nParts} stratified partitions are required`,
      );
    }
  }
}

/**
 * Stratified cell counts: alloc[c][p] rows of class c go to partition p.
 * 1. Partition totals = largest remainder over n (same totals as unstratified).
 * 2. Cells start at floor(n_c · T_p / n), raised to 1 when the class has at
 *    least one row per partition (every class appears in every partition when
 *    feasible), then trimmed back so no partition or class is over-allocated.
 * 3. Remaining rows go cell by cell to the largest shortfall (ideal − current),
 *    only where both the class and the partition still have room. Row and
 *    column sums are integers with equal totals, so this always completes.
 */
export function stratifiedAllocation(classCounts: number[], props: number[]): number[][] {
  const n = classCounts.reduce((a, b) => a + b, 0);
  const totals = takeSizes(n, props);
  const nP = props.length;
  const ideal = classCounts.map((nc) => totals.map((t) => (n > 0 ? (nc * t) / n : 0)));
  const alloc = ideal.map((row, c) =>
    row.map((x, p) => {
      const f = Math.floor(x);
      return f === 0 && classCounts[c]! >= nP && totals[p]! > 0 ? 1 : f;
    }),
  );
  const over = (c: number, p: number) => alloc[c]![p]! - ideal[c]![p]!;
  const colSum = (p: number) => alloc.reduce((a, r) => a + r[p]!, 0);
  const rowSum = (c: number) => alloc[c]!.reduce((a, b) => a + b, 0);
  // Trim over-full partitions: prefer cells > 1, then any cell > 0.
  for (let p = 0; p < nP; p++) {
    while (colSum(p) > totals[p]!) {
      let best = -1;
      for (const floor of [1, 0]) {
        for (let c = 0; c < alloc.length; c++) {
          if (alloc[c]![p]! > floor && (best < 0 || over(c, p) > over(best, p))) best = c;
        }
        if (best >= 0) break;
      }
      alloc[best]![p]!--;
    }
  }
  // Trim over-full classes (a min-1 raise can push a class past n_c): take
  // from cells > 1 first so every partition keeps the class.
  for (let c = 0; c < alloc.length; c++) {
    while (rowSum(c) > classCounts[c]!) {
      let best = -1;
      for (const floor of [1, 0]) {
        for (let p = 0; p < nP; p++) {
          if (alloc[c]![p]! > floor && (best < 0 || over(c, p) > over(c, best))) best = p;
        }
        if (best >= 0) break;
      }
      alloc[c]![best]!--;
    }
  }
  const rowLeft = classCounts.map((nc, c) => nc - rowSum(c));
  const colLeft = totals.map((t, p) => t - colSum(p));
  let left = rowLeft.reduce((a, b) => a + b, 0);
  while (left > 0) {
    let bc = -1;
    let bp = -1;
    for (let c = 0; c < alloc.length; c++) {
      if (rowLeft[c]! <= 0) continue;
      for (let p = 0; p < nP; p++) {
        if (colLeft[p]! <= 0) continue;
        if (bc < 0 || -over(c, p) > -over(bc, bp)) {
          bc = c;
          bp = p;
        }
      }
    }
    alloc[bc]![bp]!++;
    rowLeft[bc]!--;
    colLeft[bp]!--;
    left--;
  }
  return alloc;
}

/**
 * Stratified partition: per-class allocation from `stratifiedAllocation`,
 * rows taken from each class's shuffled order, then each partition shuffled
 * with the split stream so it is not ordered by class.
 */
function stratifiedPartitions(
  exports: EngineExports,
  ds: CanonicalDataset,
  colName: string,
  props: number[],
  names: Array<"train" | "validation" | "test">,
  seed: bigint,
  shuffle: boolean,
): SplitPartition[] {
  const col = requireColumn(ds, colName);
  const blocks = stratifyBlocks(ds.rowIds.length, col);
  const classKeys = [...blocks.keys()].sort();
  const alloc = stratifiedAllocation(
    classKeys.map((k) => blocks.get(k)!.length),
    props,
  );
  const buckets: number[][] = names.map(() => []);
  let salt = 0n;
  classKeys.forEach((k, c) => {
    const rows = [...blocks.get(k)!];
    const order = shuffle
      ? fisherYatesIndices(exports, rows.length, seed + salt, "split").map(
          (i) => rows[i]!,
        )
      : rows;
    let offset = 0;
    for (let p = 0; p < names.length; p++) {
      const take = alloc[c]![p]!;
      for (let t = offset; t < offset + take && t < order.length; t++) buckets[p]!.push(order[t]!);
      offset += take;
    }
    salt += 1n;
  });
  return names.map((name, i) => {
    const b = buckets[i]!;
    if (!shuffle) return { name, rowIndices: b.sort((x, y) => x - y) };
    const perm = fisherYatesIndices(exports, b.length, seed + salt + BigInt(i), "split");
    return { name, rowIndices: perm.map((j) => b[j]!) };
  });
}

export interface TrainTestOptions {
  train?: number;
  test?: number;
  seed?: bigint;
  shuffle?: boolean;
  stratifyColumn?: string | null;
}

export function splitTrainTest(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: TrainTestOptions = {},
): SplitResult {
  const train = options.train ?? FACTORY_TRAIN_TEST.train;
  const test = options.test ?? FACTORY_TRAIN_TEST.test;
  proportionsOk([train, test]);
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  const shuffle = options.shuffle ?? FACTORY_SPLIT_SHUFFLE;
  const n = ds.rowIds.length;
  const sizes = takeSizes(n, [train, test]);

  let partitions: SplitPartition[];
  if (options.stratifyColumn) {
    ensureStratifyFeasible(ds, options.stratifyColumn, 2);
    partitions = stratifiedPartitions(
      exports,
      ds,
      options.stratifyColumn,
      [train, test],
      ["train", "test"],
      seed,
      shuffle,
    );
  } else {
    const order = shuffle
      ? fisherYatesIndices(exports, n, seed, "split")
      : Array.from({ length: n }, (_, i) => i);
    partitions = assembleFromOrder(order, sizes, ["train", "test"]);
  }
  return {
    kind: "train_test",
    seed,
    shuffle,
    stratified: !!options.stratifyColumn,
    partitions,
    rowIdsByPartition: withRowIds(ds, partitions),
  };
}

export interface TrainValTestOptions {
  train?: number;
  validation?: number;
  test?: number;
  seed?: bigint;
  shuffle?: boolean;
  stratifyColumn?: string | null;
}

export function splitTrainValTest(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: TrainValTestOptions = {},
): SplitResult {
  const train = options.train ?? FACTORY_TRAIN_VAL_TEST.train;
  const validation = options.validation ?? FACTORY_TRAIN_VAL_TEST.validation;
  const test = options.test ?? FACTORY_TRAIN_VAL_TEST.test;
  proportionsOk([train, validation, test]);
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  const shuffle = options.shuffle ?? FACTORY_SPLIT_SHUFFLE;
  const n = ds.rowIds.length;
  const sizes = takeSizes(n, [train, validation, test]);

  let partitions: SplitPartition[];
  if (options.stratifyColumn) {
    ensureStratifyFeasible(ds, options.stratifyColumn, 3);
    partitions = stratifiedPartitions(
      exports,
      ds,
      options.stratifyColumn,
      [train, validation, test],
      ["train", "validation", "test"],
      seed,
      shuffle,
    );
  } else {
    const order = shuffle
      ? fisherYatesIndices(exports, n, seed, "split")
      : Array.from({ length: n }, (_, i) => i);
    partitions = assembleFromOrder(order, sizes, [
      "train",
      "validation",
      "test",
    ]);
  }
  return {
    kind: "train_val_test",
    seed,
    shuffle,
    stratified: !!options.stratifyColumn,
    partitions,
    rowIdsByPartition: withRowIds(ds, partitions),
  };
}

export interface TemporalOptions {
  mode?: "train_test" | "train_val_test";
  train?: number;
  validation?: number;
  test?: number;
  seed?: bigint;
}

/** Temporal split: never shuffles; requires a time column sorted ascending. */
export function splitTemporal(
  ds: CanonicalDataset,
  timeColumn: string,
  options: TemporalOptions = {},
): SplitResult {
  const col = requireColumn(ds, timeColumn);
  if (
    col.meta.storedType !== "Date" &&
    col.meta.storedType !== "Datetime" &&
    col.meta.storedType !== "Integer" &&
    col.meta.storedType !== "Float"
  ) {
    throw new Error(
      "Temporal split requires Date, Datetime, Integer, or Float time column",
    );
  }
  for (let i = 0; i < ds.rowIds.length; i++) {
    if (!col.valid[i]) {
      throw new Error("Temporal split time column cannot contain missing values");
    }
  }

  const n = ds.rowIds.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const av = timeValue(col, a);
    const bv = timeValue(col, b);
    return av < bv ? -1 : av > bv ? 1 : a - b;
  });

  const mode = options.mode ?? "train_test";
  if (mode === "train_val_test") {
    const tr = options.train ?? FACTORY_TRAIN_VAL_TEST.train;
    const validation = options.validation ?? FACTORY_TRAIN_VAL_TEST.validation;
    const test = options.test ?? FACTORY_TRAIN_VAL_TEST.test;
    proportionsOk([tr, validation, test]);
    const sizes = takeSizes(n, [tr, validation, test]);
    const partitions = assembleFromOrder(order, sizes, [
      "train",
      "validation",
      "test",
    ]);
    return {
      kind: "temporal",
      seed: options.seed ?? FACTORY_SPLIT_SEED,
      shuffle: false,
      stratified: false,
      partitions,
      rowIdsByPartition: withRowIds(ds, partitions),
    };
  }

  const tr = options.train ?? FACTORY_TRAIN_TEST.train;
  const test = options.test ?? FACTORY_TRAIN_TEST.test;
  proportionsOk([tr, test]);
  const sizes = takeSizes(n, [tr, test]);
  const partitions = assembleFromOrder(order, sizes, ["train", "test"]);
  return {
    kind: "temporal",
    seed: options.seed ?? FACTORY_SPLIT_SEED,
    shuffle: false,
    stratified: false,
    partitions,
    rowIdsByPartition: withRowIds(ds, partitions),
  };
}

/** A cell of a time column, to be compared with `<` and `>` (a whole number as it is: a decimal number would round a long one). */
export function timeValue(col: ColumnData, row: number): number | bigint {
  const v = col.values[row];
  if (typeof v === "number" || typeof v === "bigint") return v;
  if (typeof v === "string") return Date.parse(v);
  return (v as { epochMs: number }).epochMs;
}

/** Group split: all rows of a group stay together. */
export function splitByGroup(
  exports: EngineExports,
  ds: CanonicalDataset,
  groupColumn: string,
  options: TrainTestOptions = {},
): SplitResult {
  const col = requireColumn(ds, groupColumn);
  const train = options.train ?? FACTORY_TRAIN_TEST.train;
  const test = options.test ?? FACTORY_TRAIN_TEST.test;
  proportionsOk([train, test]);
  const seed = options.seed ?? FACTORY_SPLIT_SEED;

  const groups = new Map<string, number[]>();
  const groupOrder: string[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    const p = keyPart(col, i);
    if (p.missing) throw new Error("Group split keys cannot be missing");
    if (!groups.has(p.text)) {
      groups.set(p.text, []);
      groupOrder.push(p.text);
    }
    groups.get(p.text)!.push(i);
  }

  // Unshuffled: groups in order of first appearance (the first ones train), as an unshuffled row split.
  const gIdx = options.shuffle === false ? groupOrder.map((_, i) => i) : fisherYatesIndices(exports, groupOrder.length, seed, "split");
  const shuffledGroups = gIdx.map((i) => groupOrder[i]!);
  const sizes = takeSizes(shuffledGroups.length, [train, test]);
  const trainGroups = new Set(shuffledGroups.slice(0, sizes[0]));
  const trainIndices: number[] = [];
  const testIndices: number[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    const p = keyPart(col, i);
    if (p.missing) throw new Error("Group split keys cannot be missing");
    if (trainGroups.has(p.text)) trainIndices.push(i);
    else testIndices.push(i);
  }
  const partitions: SplitPartition[] = [
    { name: "train", rowIndices: trainIndices },
    { name: "test", rowIndices: testIndices },
  ];
  return {
    kind: "group",
    seed,
    shuffle: true,
    stratified: false,
    partitions,
    rowIdsByPartition: withRowIds(ds, partitions),
  };
}
