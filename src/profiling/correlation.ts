/**
 * F-36 correlation matrix — Pearson (factory) / Spearman / Kendall τ-b, with p-values.
 * Pairwise complete observations. Constant columns → undefined, not zero.
 */

import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { kendallTauB, pearsonTest, rankAverage, spearmanTest } from "../engine/stats-api";
import { isNumericProfileType } from "./profile";
import type { CorrMethod, CorrelationCell, CorrelationMatrix } from "./types";

function numericAt(col: ColumnData, row: number): number | null {
  if (!col.valid[row]) return null;
  const v = col.values[row];
  let n: number;
  if (typeof v === "number") n = v;
  else if (typeof v === "bigint") n = Number(v);
  else if (typeof v === "boolean") n = v ? 1 : 0;
  else return null;
  return Number.isFinite(n) ? n : null;
}

/** Average ranks for ties (1-based ranks, mid-rank for ties), computed in Wasm. */
export function averageRanks(exports: EngineExports, values: number[]): number[] {
  if (values.length === 0) return [];
  return rankAverage(exports, values);
}

/** Coefficient and two-sided p-value on complete pairs (all arithmetic in Wasm). */
function correlationOnPairs(
  exports: EngineExports,
  method: CorrMethod,
  xs: number[],
  ys: number[],
): { value: number | null; pValue: number | null; reason: string | null } {
  if (xs.length < 2) return { value: null, pValue: null, reason: "pairwise_n_lt_2" };
  if (xs.every((v) => v === xs[0]) || ys.every((v) => v === ys[0])) {
    return { value: null, pValue: null, reason: "constant_column" };
  }
  try {
    const r = method === "kendall" ? kendallTauB(exports, xs, ys) : method === "spearman" ? spearmanTest(exports, xs, ys) : pearsonTest(exports, xs, ys);
    if (!Number.isFinite(r.coefficient)) return { value: null, pValue: null, reason: "non_finite" };
    return { value: Math.max(-1, Math.min(1, r.coefficient)), pValue: Number.isFinite(r.pValue) ? r.pValue : null, reason: null };
  } catch {
    return { value: null, pValue: null, reason: "insufficient_finite" };
  }
}

function pairwiseComplete(
  a: ColumnData,
  b: ColumnData,
): { xs: number[]; ys: number[] } {
  const xs: number[] = [];
  const ys: number[] = [];
  const n = Math.min(a.values.length, b.values.length);
  for (let r = 0; r < n; r++) {
    const xa = numericAt(a, r);
    const yb = numericAt(b, r);
    if (xa == null || yb == null) continue;
    xs.push(xa);
    ys.push(yb);
  }
  return { xs, ys };
}

/**
 * Build full correlation matrix for numeric columns (including Boolean as 0/1).
 */
export function computeCorrelationMatrix(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: {
    method?: CorrMethod;
    stageLabel?: string;
    columns?: string[];
  } = {},
): CorrelationMatrix {
  const method = options.method ?? "pearson";
  const stageLabel = options.stageLabel ?? "exploration";
  let cols = ds.columns.filter(isNumericProfileType);
  if (options.columns && options.columns.length) {
    const want = new Set(options.columns);
    cols = cols.filter(
      (c) => want.has(c.meta.name) || want.has(c.meta.id),
    );
  }
  const columnNames = cols.map((c) => c.meta.name);
  const cells: CorrelationCell[] = [];

  for (let i = 0; i < cols.length; i++) {
    for (let j = i; j < cols.length; j++) {
      if (i === j) {
        const finite: number[] = [];
        for (let r = 0; r < cols[i]!.values.length; r++) {
          const v = numericAt(cols[i]!, r);
          if (v != null) finite.push(v);
        }
        const constant =
          finite.length < 2 ||
          finite.every((v) => v === finite[0]);
        cells.push({
          i,
          j,
          value: constant ? null : 1,
          pairwiseCount: finite.length,
          undefinedReason: constant ? "constant_column" : null,
          pValue: null,
        });
        continue;
      }
      const { xs, ys } = pairwiseComplete(cols[i]!, cols[j]!);
      const { value, pValue, reason } = correlationOnPairs(exports, method, xs, ys);
      cells.push({
        i,
        j,
        value,
        pairwiseCount: xs.length,
        undefinedReason: reason,
        pValue,
      });
      // Symmetric
      cells.push({
        i: j,
        j: i,
        value,
        pairwiseCount: xs.length,
        undefinedReason: reason,
        pValue,
      });
    }
  }

  return { method, columnNames, cells, stageLabel };
}
