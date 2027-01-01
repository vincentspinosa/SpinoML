/**
 * column profiling — numeric + categorical.
 * Mean / sample std / type-7 quantiles via Wasm; skewness is adjusted Fisher-Pearson.
 */

import { holdsLong, isLong, type CanonicalDataset, type ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { quantileType7 } from "../engine/api";
import { alloc, readI32, writeF64 } from "../engine/memory";
import {
  apiMean,
  apiSampleStd,
} from "../preprocessing/ops/agg-wasm";
import { describeMoments } from "../engine/prep2-api";
import { compareCodePoints } from "../preprocessing/ops/helpers";
import type { CategoricalProfile, NumericProfile } from "./types";

function finiteNumeric(col: ColumnData): number[] {
  const out: number[] = [];
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) continue;
    const v = col.values[i];
    let n: number;
    if (typeof v === "number") n = v;
    else if (typeof v === "bigint") n = Number(v);
    else if (typeof v === "boolean") n = v ? 1 : 0;
    else continue;
    if (Number.isFinite(n)) out.push(n);
  }
  return out;
}

function sortViaWasm(exports: EngineExports, values: number[]): number[] {
  if (values.length === 0) return [];
  const n = values.length;
  const ptr = alloc(exports, n * 8);
  const idxPtr = alloc(exports, n * 4);
  writeF64(exports, ptr, values);
  const rc = exports.argsort(ptr, n, idxPtr);
  if (rc !== 0) throw new Error(`argsort failed: ${rc}`);
  const order = readI32(exports, idxPtr, n);
  return Array.from(order, (i) => values[i]!);
}

/** Most frequent value (smallest on ties), its count, and the number of distinct values. */
function modeOf(sorted: number[]): { mode: number | null; modeCount: number; uniqueCount: number } {
  let mode: number | null = null;
  let best = 0;
  let unique = 0;
  for (let i = 0; i < sorted.length; ) {
    let j = i;
    while (j < sorted.length && sorted[j] === sorted[i]) j++;
    unique++;
    if (j - i > best) {
      best = j - i;
      mode = sorted[i]!;
    }
    i = j;
  }
  return { mode, modeCount: best, uniqueCount: unique };
}

/** The same for whole numbers that a decimal number would round: compared digit by digit. */
function modeOfLong(col: ColumnData): { mode: number | string; modeCount: number; uniqueCount: number } {
  const counts = new Map<bigint, number>();
  (col.values as bigint[]).forEach((v, i) => col.valid[i] && counts.set(v, (counts.get(v) ?? 0) + 1));
  const [mode, modeCount] = [...counts].reduce((a, b) => (b[1] > a[1] || (b[1] === a[1] && b[0] < a[0]) ? b : a));
  return { mode: isLong(mode) ? String(mode) : Number(mode), modeCount, uniqueCount: counts.size };
}

export function profileNumericColumn(
  exports: EngineExports,
  col: ColumnData,
): NumericProfile {
  const missingCount = col.valid.filter((v) => !v).length;
  const finite = finiteNumeric(col);
  const count = finite.length;
  if (count === 0) {
    return {
      columnName: col.meta.name,
      count: 0,
      missingCount,
      mean: null,
      sampleStd: null,
      min: null,
      q1: null,
      q2: null,
      q3: null,
      max: null,
      skewness: null,
      kurtosis: null,
      uniqueCount: 0,
      mode: null,
      modeCount: 0,
      cv: null,
      zeroCount: 0,
      zeroFraction: null,
    };
  }
  const mean = apiMean(exports, finite);
  const sampleStd = count >= 2 ? apiSampleStd(exports, finite) : null;
  const sorted = sortViaWasm(exports, finite);
  const min = quantileType7(exports, sorted, 0);
  const q1 = quantileType7(exports, sorted, 0.25);
  const q2 = quantileType7(exports, sorted, 0.5);
  const q3 = quantileType7(exports, sorted, 0.75);
  const max = quantileType7(exports, sorted, 1);
  const moments = describeMoments(exports, finite);
  const m = holdsLong(col) ? modeOfLong(col) : modeOf(sorted);
  return {
    columnName: col.meta.name,
    count,
    missingCount,
    mean,
    sampleStd,
    min,
    q1,
    q2,
    q3,
    max,
    skewness: moments.skewness,
    kurtosis: moments.kurtosis,
    uniqueCount: m.uniqueCount,
    mode: m.mode,
    modeCount: m.modeCount,
    cv: moments.cv,
    zeroCount: moments.zeroCount,
    zeroFraction: moments.zeroFraction,
  };
}

export function profileCategoricalColumn(col: ColumnData): CategoricalProfile {
  const missingCount = col.valid.filter((v) => !v).length;
  const counts = new Map<string, number>();
  let count = 0;
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) continue;
    const v = String(col.values[i]);
    counts.set(v, (counts.get(v) ?? 0) + 1);
    count++;
  }
  // order when categories known; else first-appearance then string.
  const order =
    col.meta.categories && col.meta.categories.length
      ? [...col.meta.categories]
      : [...counts.keys()];
  for (const k of counts.keys()) {
    if (!order.includes(k)) order.push(k);
  }
  const levels = order
    .filter((k) => counts.has(k))
    .map((category) => {
      const c = counts.get(category)!;
      return {
        category,
        count: c,
        proportion: count > 0 ? c / count : 0,
      };
    });
  let mode: string | null = null;
  let modeCount = 0;
  for (const l of levels) {
    if (l.count > modeCount || (l.count === modeCount && compareCodePoints(l.category, mode!) < 0)) {
      mode = l.category;
      modeCount = l.count;
    }
  }
  return {
    columnName: col.meta.name,
    count,
    missingCount,
    levels,
    uniqueCount: levels.length,
    mode,
    modeCount,
  };
}

export function isNumericProfileType(col: ColumnData): boolean {
  return (
    col.meta.storedType === "Float" ||
    col.meta.storedType === "Integer" ||
    col.meta.storedType === "Boolean"
  );
}

export function isCategoricalProfileType(col: ColumnData): boolean {
  return (
    col.meta.storedType === "Categorical" || col.meta.storedType === "Text"
  );
}

export function profileDataset(
  exports: EngineExports,
  ds: CanonicalDataset,
): {
  numeric: NumericProfile[];
  categorical: CategoricalProfile[];
} {
  const numeric: NumericProfile[] = [];
  const categorical: CategoricalProfile[] = [];
  for (const col of ds.columns) {
    if (isNumericProfileType(col)) {
      numeric.push(profileNumericColumn(exports, col));
    } else if (isCategoricalProfileType(col)) {
      categorical.push(profileCategoricalColumn(col));
    }
  }
  return { numeric, categorical };
}
