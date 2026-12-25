/**
 * Cross-validation fold factories (F-47).
 * Preprocessing must fit inside each training fold (leakage module).
 * Shuffle uses the PRNG "fold" stream — never Math.random.
 */

import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { keyPart } from "../ops/helpers";
import { fisherYatesIndices } from "./prng-shuffle";
import {
  FACTORY_CV_FOLDS,
  FACTORY_CV_REPEATS,
  FACTORY_CV_SHUFFLE_GROUP_TIME,
  FACTORY_CV_SHUFFLE_KFOLD,
  FACTORY_SPLIT_SEED,
  type CvResult,
  type FoldSplit,
} from "./types";

function requireColumn(ds: CanonicalDataset, ref: string): ColumnData {
  const col =
    ds.columns.find((c) => c.meta.name === ref) ??
    ds.columns.find((c) => c.meta.id === ref);
  if (!col) throw new Error(`Unknown column: ${ref}`);
  return col;
}

function checkFoldsRepeats(nFolds: number, nRepeats: number): void {
  if (!Number.isInteger(nFolds) || nFolds < 2) {
    throw new Error("nFolds must be an integer >= 2");
  }
  if (!Number.isInteger(nRepeats) || nRepeats < 1 || nRepeats > 50) {
    throw new Error("nRepeats must be an integer in [1, 50] (F-47)");
  }
}

function foldSizes(n: number, nFolds: number): number[] {
  const base = Math.floor(n / nFolds);
  const rem = n % nFolds;
  return Array.from({ length: nFolds }, (_, i) => base + (i < rem ? 1 : 0));
}

function foldsFromOrder(order: number[], nFolds: number, repeat: number): FoldSplit[] {
  const sizes = foldSizes(order.length, nFolds);
  const buckets: number[][] = [];
  let offset = 0;
  for (const sz of sizes) {
    buckets.push(order.slice(offset, offset + sz));
    offset += sz;
  }
  const folds: FoldSplit[] = [];
  for (let f = 0; f < nFolds; f++) {
    const testIndices = buckets[f]!;
    const trainIndices: number[] = [];
    for (let g = 0; g < nFolds; g++) {
      if (g === f) continue;
      for (const i of buckets[g]!) trainIndices.push(i);
    }
    folds.push({ repeat, fold: f, trainIndices, testIndices });
  }
  return folds;
}

export interface KFoldOptions {
  nFolds?: number;
  nRepeats?: number;
  seed?: bigint;
  shuffle?: boolean;
}

export function kFold(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: KFoldOptions = {},
): CvResult {
  const nFolds = options.nFolds ?? FACTORY_CV_FOLDS;
  const nRepeats = options.nRepeats ?? FACTORY_CV_REPEATS;
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  const shuffle = options.shuffle ?? FACTORY_CV_SHUFFLE_KFOLD;
  checkFoldsRepeats(nFolds, nRepeats);
  const n = ds.rowIds.length;
  if (n < nFolds) throw new Error(`Need at least ${nFolds} rows for ${nFolds}-fold CV`);

  const folds: FoldSplit[] = [];
  for (let r = 0; r < nRepeats; r++) {
    const order = shuffle
      ? fisherYatesIndices(exports, n, seed + BigInt(r), "fold")
      : Array.from({ length: n }, (_, i) => i);
    for (const f of foldsFromOrder(order, nFolds, r)) folds.push(f);
  }
  return {
    kind: "kfold",
    nFolds,
    nRepeats,
    seed,
    shuffle,
    folds,
  };
}

function stratifyBlocks(n: number, y: ColumnData): Map<string, number[]> {
  const map = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const p = keyPart(y, i);
    if (p.missing) throw new Error("Stratification target cannot be missing");
    const list = map.get(p.text) ?? [];
    list.push(i);
    map.set(p.text, list);
  }
  return map;
}

export interface StratifiedKFoldOptions extends KFoldOptions {
  stratifyColumn: string;
}

export function stratifiedKFold(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: StratifiedKFoldOptions,
): CvResult {
  const nFolds = options.nFolds ?? FACTORY_CV_FOLDS;
  const nRepeats = options.nRepeats ?? FACTORY_CV_REPEATS;
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  const shuffle = options.shuffle ?? FACTORY_CV_SHUFFLE_KFOLD;
  checkFoldsRepeats(nFolds, nRepeats);

  const y = requireColumn(ds, options.stratifyColumn);
  const baseBlocks = stratifyBlocks(ds.rowIds.length, y);
  for (const [label, rows] of baseBlocks) {
    if (rows.length < nFolds) {
      throw new Error(
        `Class "${label}" has ${rows.length} rows but ${nFolds} stratified folds are required (F-47/P-31)`,
      );
    }
  }

  // scikit-learn's StratifiedKFold (_make_test_folds): classes in order of first appearance; the fold sizes
  // of class k are the counts of k in sorted_labels[f::nFolds] (fold totals stay balanced); within a class
  // the rows, in data order, take folds 0, 0, …, 1, 1, … (shuffle: those fold labels permuted).
  const classKeys = [...baseBlocks.keys()]; // Map insertion order = order of first appearance
  const n = ds.rowIds.length;
  const sortedLabels: number[] = [];
  classKeys.forEach((k, ci) => {
    for (let i = 0; i < baseBlocks.get(k)!.length; i++) sortedLabels.push(ci);
  });
  const allocation = Array.from({ length: nFolds }, (_, f) => {
    const cnt = new Array(classKeys.length).fill(0);
    for (let i = f; i < n; i += nFolds) cnt[sortedLabels[i]!]++;
    return cnt;
  });
  const folds: FoldSplit[] = [];
  for (let r = 0; r < nRepeats; r++) {
    const testFold = new Array<number>(n).fill(-1);
    let salt = 0n;
    classKeys.forEach((k, ci) => {
      const rows = baseBlocks.get(k)!;
      const labels: number[] = [];
      for (let f = 0; f < nFolds; f++) for (let j = 0; j < allocation[f]![ci]!; j++) labels.push(f);
      const order = shuffle ? fisherYatesIndices(exports, labels.length, seed + BigInt(r) * 1_000_003n + salt, "fold").map((i) => labels[i]!) : labels;
      rows.forEach((row, j) => (testFold[row] = order[j]!));
      salt += 1n;
    });
    for (let f = 0; f < nFolds; f++) {
      const testIndices: number[] = [];
      const trainIndices: number[] = [];
      for (let i = 0; i < n; i++) (testFold[i] === f ? testIndices : trainIndices).push(i);
      folds.push({ repeat: r, fold: f, trainIndices, testIndices });
    }
  }


  return {
    kind: "stratified_kfold",
    nFolds,
    nRepeats,
    seed,
    shuffle,
    folds,
  };
}

export interface GroupKFoldOptions {
  groupColumn: string;
  nFolds?: number;
  nRepeats?: number;
  seed?: bigint;
  /** Factory false for group K-fold (F-47). */
  shuffle?: boolean;
}

export function groupKFold(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: GroupKFoldOptions,
): CvResult {
  const nFolds = options.nFolds ?? FACTORY_CV_FOLDS;
  const nRepeats = options.nRepeats ?? FACTORY_CV_REPEATS;
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  const shuffle = options.shuffle ?? FACTORY_CV_SHUFFLE_GROUP_TIME;
  checkFoldsRepeats(nFolds, nRepeats);

  const col = requireColumn(ds, options.groupColumn);
  const groups = new Map<string, number[]>();
  const groupOrder: string[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    const p = keyPart(col, i);
    if (p.missing) throw new Error("Group K-fold keys cannot be missing");
    if (!groups.has(p.text)) {
      groups.set(p.text, []);
      groupOrder.push(p.text);
    }
    groups.get(p.text)!.push(i);
  }
  if (groupOrder.length < nFolds) {
    throw new Error(
      `Need at least ${nFolds} groups for group ${nFolds}-fold; got ${groupOrder.length}`,
    );
  }

  const folds: FoldSplit[] = [];
  for (let r = 0; r < nRepeats; r++) {
    const gIdx = shuffle
      ? fisherYatesIndices(exports, groupOrder.length, seed + BigInt(r), "fold")
      : Array.from({ length: groupOrder.length }, (_, i) => i);
    // Unshuffled: scikit-learn's GroupKFold — groups in np.unique order (numeric labels numerically,
    // text by code point), the largest first, ties in descending label order (its argsort(sizes)[::-1]),
    // each to the lightest fold (the first on ties). Shuffled: the seeded group order, then by size.
    const numericKeys = !shuffle && groupOrder.every((g) => g.trim() !== "" && Number.isFinite(Number(g)));
    const byLabel = (a: string, b: string) => (numericKeys ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0);
    const ordered = shuffle ? gIdx.map((i) => groupOrder[i]!) : [...groupOrder].sort(byLabel);
    const rank = new Map(ordered.map((g, i) => [g, i]));
    const foldGroups: string[][] = Array.from({ length: nFolds }, () => []);
    const foldCounts = Array.from({ length: nFolds }, () => 0);
    const bySize = [...ordered].sort(
      (a, b) => groups.get(b)!.length - groups.get(a)!.length || (shuffle ? rank.get(a)! - rank.get(b)! : rank.get(b)! - rank.get(a)!),
    );
    for (const g of bySize) {
      let best = 0;
      for (let f = 1; f < nFolds; f++) {
        if (foldCounts[f]! < foldCounts[best]!) best = f;
      }
      foldGroups[best]!.push(g);
      foldCounts[best]! += groups.get(g)!.length;
    }

    for (let f = 0; f < nFolds; f++) {
      const testSet = new Set(foldGroups[f]!);
      const trainIndices: number[] = [];
      const testIndices: number[] = [];
      for (const g of ordered) {
        const rows = groups.get(g)!;
        if (testSet.has(g)) for (const i of rows) testIndices.push(i);
        else for (const i of rows) trainIndices.push(i);
      }
      folds.push({ repeat: r, fold: f, trainIndices, testIndices });
    }
  }

  return {
    kind: "group_kfold",
    nFolds,
    nRepeats,
    seed,
    shuffle,
    folds,
  };
}

/**
 * Expanding-window time-series split (sklearn TimeSeriesSplit, F-61 ref 1.10.0).
 * Never shuffles. Requires rows already in time order (or a sortable time column).
 */
export interface TimeSeriesSplitOptions {
  nFolds?: number;
  timeColumn?: string;
  seed?: bigint;
}

export function timeSeriesSplit(
  ds: CanonicalDataset,
  options: TimeSeriesSplitOptions = {},
): CvResult {
  const nFolds = options.nFolds ?? FACTORY_CV_FOLDS;
  const seed = options.seed ?? FACTORY_SPLIT_SEED;
  checkFoldsRepeats(nFolds, 1);

  let order = Array.from({ length: ds.rowIds.length }, (_, i) => i);
  if (options.timeColumn) {
    const col = requireColumn(ds, options.timeColumn);
    for (let i = 0; i < ds.rowIds.length; i++) {
      if (!col.valid[i]) {
        throw new Error("Time-series split time column cannot contain missing values");
      }
    }
    order.sort((a, b) => {
      const av = timeValue(col, a);
      const bv = timeValue(col, b);
      return av < bv ? -1 : av > bv ? 1 : a - b;
    });
  }

  const n = order.length;
  const nSplits = nFolds;
  const nSamples = n;
  const testSize = Math.floor(nSamples / (nSplits + 1));
  if (testSize < 1) {
    throw new Error(
      `Not enough samples (${nSamples}) for ${nSplits} time-series folds`,
    );
  }

  const folds: FoldSplit[] = [];
  for (let i = 0; i < nSplits; i++) {
    const testStart = nSamples - (nSplits - i) * testSize;
    const testEnd = testStart + testSize;
    const trainIndices = order.slice(0, testStart);
    const testIndices = order.slice(testStart, testEnd);
    if (trainIndices.length === 0) {
      throw new Error("Time-series fold produced empty training set");
    }
    folds.push({
      repeat: 0,
      fold: i,
      trainIndices,
      testIndices,
    });
  }

  return {
    kind: "timeseries",
    nFolds: nSplits,
    nRepeats: 1,
    seed,
    shuffle: false,
    folds,
  };
}

function timeValue(col: ColumnData, row: number): number {
  const v = col.values[row];
  if (typeof v === "number") return v;
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "string") return Date.parse(v);
  return (v as { epochMs: number }).epochMs;
}

/** sklearn LeaveOneOut: n folds, test = [i], train = the other rows in order. */
export function leaveOneOut(ds: CanonicalDataset, options: { maxFolds?: number } = {}): CvResult {
  const n = ds.rowIds.length;
  const cap = options.maxFolds ?? 5000;
  if (n < 2) throw new Error("Leave-one-out needs at least 2 rows");
  if (n > cap) throw new Error(`Leave-one-out would fit ${n} models (limit ${cap}): use K-fold.`);
  const folds: FoldSplit[] = [];
  for (let i = 0; i < n; i++) {
    const trainIndices: number[] = [];
    for (let j = 0; j < n; j++) if (j !== i) trainIndices.push(j);
    folds.push({ repeat: 0, fold: i, trainIndices, testIndices: [i] });
  }
  return { kind: "leave_one_out", nFolds: n, nRepeats: 1, seed: 0n, shuffle: false, folds };
}

function* combinations(n: number, p: number): Generator<number[]> {
  const idx = Array.from({ length: p }, (_, i) => i);
  while (true) {
    yield [...idx];
    let i = p - 1;
    while (i >= 0 && idx[i] === n - p + i) i--;
    if (i < 0) return;
    idx[i]!++;
    for (let j = i + 1; j < p; j++) idx[j] = idx[j - 1]! + 1;
  }
}

/**
 * sklearn LeavePGroupsOut: every combination of p distinct groups (sorted
 * group values, lexicographic combination order) is a test fold.
 */
export function leavePGroupsOut(
  ds: CanonicalDataset,
  options: { groupColumn: string; p: number; maxFolds?: number },
): CvResult {
  const col = requireColumn(ds, options.groupColumn);
  const p = options.p;
  const cap = options.maxFolds ?? 5000;
  const numeric = col.meta.storedType === "Integer" || col.meta.storedType === "Float" || col.meta.storedType === "Boolean";
  const rowsBy = new Map<string, number[]>();
  const sortKey = new Map<string, number | string>();
  for (let i = 0; i < ds.rowIds.length; i++) {
    const k = keyPart(col, i);
    if (k.missing) throw new Error("Leave-P-groups-out keys cannot be missing");
    if (!rowsBy.has(k.text)) {
      rowsBy.set(k.text, []);
      const v = col.values[i];
      sortKey.set(k.text, numeric ? Number(typeof v === "boolean" ? (v ? 1 : 0) : v) : k.text);
    }
    rowsBy.get(k.text)!.push(i);
  }
  const groups = [...rowsBy.keys()].sort((a, b) => {
    const x = sortKey.get(a)!;
    const y = sortKey.get(b)!;
    return x < y ? -1 : x > y ? 1 : 0;
  });
  const G = groups.length;
  if (!Number.isInteger(p) || p < 1 || p >= G) throw new Error(`p must be an integer in [1, ${G - 1}] (number of groups − 1)`);
  let count = 1;
  for (let i = 0; i < p; i++) count = (count * (G - i)) / (i + 1);
  if (count > cap) throw new Error(`Leave-${p}-groups-out gives ${Math.round(count)} folds (limit ${cap}): use group K-fold.`);
  const gOf = new Array<number>(ds.rowIds.length);
  groups.forEach((g, gi) => rowsBy.get(g)!.forEach((r) => (gOf[r] = gi)));
  const folds: FoldSplit[] = [];
  let f = 0;
  for (const combo of combinations(G, p)) {
    const test = new Set(combo);
    const trainIndices: number[] = [];
    const testIndices: number[] = [];
    for (let i = 0; i < ds.rowIds.length; i++) (test.has(gOf[i]!) ? testIndices : trainIndices).push(i);
    folds.push({ repeat: 0, fold: f++, trainIndices, testIndices });
  }
  return { kind: "leave_p_groups_out", nFolds: folds.length, nRepeats: 1, seed: 0n, shuffle: false, folds };
}
