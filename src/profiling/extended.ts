/**
 * Profiling extensions: normality tests, mixed-type
 * associations with p-values, VIF, co-missingness and class balance.
 * All statistics come from Wasm kernels (stats-api / prep2-api).
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { cellText } from "../dataset/datetime-text";
import type { EngineExports } from "../engine/types";
import { classBalance } from "../engine/prep2-api";
import {
  pearsonTest,
} from "../engine/stats-api";

function labelAt(col: ColumnData, i: number): string | null {
  return col.valid[i] ? cellText(col.values[i]!) : null;
}

// ── Co-missingness ───────────────────────────────────────────────────────

export interface CoMissingness {
  columns: string[];
  missingCount: number[];
  /** [i][j] = rows where both i and j are missing. */
  bothMissing: number[][];
  /** [i][j] = Pearson correlation of the missing indicators (pandas df.isna().corr()); null if undefined. */
  indicatorCorrelation: (number | null)[][];
}

/** Which columns tend to be missing together (columns with at least one missing value). */
export function coMissingness(ex: EngineExports, ds: CanonicalDataset): CoMissingness {
  const cols = ds.columns.filter((c) => c.valid.some((v) => !v));
  const ind: number[][] = cols.map((c) => c.valid.map((v) => (v ? 0 : 1)));
  const bothMissing = ind.map((a) => ind.map((b) => a.reduce((s, v, i) => s + (v && b[i] ? 1 : 0), 0)));
  const indicatorCorrelation = ind.map((a, i) =>
    ind.map((b, j) => {
      if (i === j) return a.every((v) => v === a[0]) ? null : 1;
      if (a.every((v) => v === a[0]) || b.every((v) => v === b[0])) return null;
      return pearsonTest(ex, a, b).coefficient;
    }),
  );
  return { columns: cols.map((c) => c.meta.name), missingCount: ind.map((a) => a.reduce((s, v) => s + v, 0)), bothMissing, indicatorCorrelation };
}

// ── Class balance ────────────────────────────────────────────────────────

export interface ClassBalanceReport {
  columnName: string;
  classes: Array<{ label: string; count: number }>;
  missingCount: number;
  entropy: number;
  /** 1 = perfectly balanced, 0 = one class. */
  normalizedEntropy: number | null;
  /** Largest / smallest class count. */
  imbalanceRatio: number;
  /** Accuracy of always predicting the majority class. */
  majorityShare: number;
  warnings: string[];
}

export function classBalanceProfile(ex: EngineExports, col: ColumnData): ClassBalanceReport {
  const counts = new Map<string, number>();
  let missing = 0;
  for (let i = 0; i < col.values.length; i++) {
    const l = labelAt(col, i);
    if (l === null) missing++;
    else counts.set(l, (counts.get(l) ?? 0) + 1);
  }
  if (!counts.size) throw new Error(`"${col.meta.name}" has no present value.`);
  const classes = [...counts.entries()].map(([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count || (a.label < b.label ? -1 : 1));
  const r = classBalance(ex, classes.map((c) => c.count));
  const warnings: string[] = [];
  const small = classes.filter((c) => c.count < 10);
  if (small.length) warnings.push(`${small.length} class(es) have fewer than 10 rows: stratify splits and prefer per-class metrics.`);
  if (r.imbalanceRatio >= 10) warnings.push(`Strong imbalance (ratio ${r.imbalanceRatio.toFixed(1)}): accuracy is misleading; use balanced accuracy, F1 or PR AUC.`);
  if (missing) warnings.push(`${missing} row(s) have a missing class.`);
  return { columnName: col.meta.name, classes, missingCount: missing, ...r, warnings };
}
