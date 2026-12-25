/**
 * Profiling extensions (engines plan 5.9): normality tests, mixed-type
 * associations with p-values, VIF, co-missingness and class balance.
 * All statistics come from Wasm kernels (stats-api / prep2-api).
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { fClassifScores } from "../engine/feature-select-api";
import { classBalance } from "../engine/prep2-api";
import {
  andersonDarling,
  cramersV,
  dagostinoK2,
  fSf,
  jarqueBera,
  kendallTauB,
  pearsonTest,
  shapiroWilk,
  spearmanTest,
  vif,
  type TestResult,
} from "../engine/stats-api";
import { isCategoricalProfileType, isNumericProfileType } from "./profile";

function numberAt(col: ColumnData, i: number): number | null {
  if (!col.valid[i]) return null;
  const v = col.values[i];
  const n = typeof v === "number" ? v : typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : NaN;
  return Number.isFinite(n) ? n : null;
}

function labelAt(col: ColumnData, i: number): string | null {
  return col.valid[i] ? String(col.values[i]) : null;
}

// ── Normality ────────────────────────────────────────────────────────────

export interface NormalityReport {
  columnName: string;
  n: number;
  /** Null with a reason when the test does not apply at this n. */
  shapiroWilk: TestResult | null;
  dagostinoK2: TestResult | null;
  andersonDarling: TestResult | null;
  jarqueBera: TestResult | null;
  notes: string[];
}

/** Shapiro–Wilk (3 ≤ n ≤ 5000), D'Agostino K² (n ≥ 8), Anderson–Darling (n ≥ 8), Jarque–Bera (n ≥ 2). */
export function normalityTests(ex: EngineExports, col: ColumnData): NormalityReport {
  const v: number[] = [];
  for (let i = 0; i < col.values.length; i++) {
    const x = numberAt(col, i);
    if (x !== null) v.push(x);
  }
  const n = v.length;
  const notes: string[] = [];
  const constant = n > 0 && v.every((x) => x === v[0]);
  if (constant) notes.push("Constant column: normality tests do not apply.");
  const run = <T extends TestResult>(ok: boolean, why: string, f: () => T): T | null => {
    if (!ok || constant) {
      if (!constant) notes.push(why);
      return null;
    }
    try {
      return f();
    } catch (e) {
      notes.push(e instanceof Error ? e.message : String(e));
      return null;
    }
  };
  return {
    columnName: col.meta.name,
    n,
    shapiroWilk: run(n >= 3 && n <= 5000, `Shapiro–Wilk needs 3 to 5000 values (n = ${n}).`, () => shapiroWilk(ex, v)),
    dagostinoK2: run(n >= 8, `D'Agostino K² needs at least 8 values (n = ${n}).`, () => dagostinoK2(ex, v)),
    andersonDarling: run(n >= 8, `Anderson–Darling needs at least 8 values (n = ${n}).`, () => andersonDarling(ex, v)),
    jarqueBera: run(n >= 2, `Jarque–Bera needs at least 2 values (n = ${n}).`, () => jarqueBera(ex, v)),
    notes,
  };
}

// ── Associations ─────────────────────────────────────────────────────────

export type AssociationMethod = "pearson" | "spearman" | "kendall" | "point_biserial" | "cramers_v" | "correlation_ratio";

export interface AssociationCell {
  a: string;
  b: string;
  method: AssociationMethod;
  /** Coefficient: r, ρ, τ-b, Cramér's V or η (correlation ratio). */
  value: number | null;
  pValue: number | null;
  n: number;
  reason: string | null;
}

/**
 * Pairwise association for any column pair, on rows where both are present:
 * numeric × numeric → Pearson / Spearman / Kendall (option); numeric × binary
 * category → point-biserial; numeric × multi-level category → correlation
 * ratio η with the one-way ANOVA p-value; category × category → Cramér's V
 * with the χ² p-value.
 */
export function associationMatrix(
  ex: EngineExports,
  ds: CanonicalDataset,
  options: { columns?: string[]; numericMethod?: "pearson" | "spearman" | "kendall" } = {},
): AssociationCell[] {
  const want = options.columns ? new Set(options.columns) : null;
  const cols = ds.columns.filter((c) => (isNumericProfileType(c) || isCategoricalProfileType(c)) && (!want || want.has(c.meta.name) || want.has(c.meta.id)));
  const out: AssociationCell[] = [];
  for (let i = 0; i < cols.length; i++) {
    for (let j = i + 1; j < cols.length; j++) out.push(association(ex, cols[i]!, cols[j]!, options.numericMethod ?? "pearson"));
  }
  return out;
}

function association(ex: EngineExports, a: ColumnData, b: ColumnData, numericMethod: "pearson" | "spearman" | "kendall"): AssociationCell {
  const an = isNumericProfileType(a);
  const bn = isNumericProfileType(b);
  const base = { a: a.meta.name, b: b.meta.name };
  const fail = (method: AssociationMethod, n: number, reason: string): AssociationCell => ({ ...base, method, value: null, pValue: null, n, reason });
  const rows = a.values.map((_, i) => i).filter((i) => (an ? numberAt(a, i) !== null : a.valid[i]) && (bn ? numberAt(b, i) !== null : b.valid[i]));
  const n = rows.length;
  if (an && bn) {
    const x = rows.map((i) => numberAt(a, i)!);
    const y = rows.map((i) => numberAt(b, i)!);
    if (n < 3) return fail(numericMethod, n, "fewer than 3 complete pairs");
    if (x.every((v) => v === x[0]) || y.every((v) => v === y[0])) return fail(numericMethod, n, "constant column");
    try {
      const r = numericMethod === "kendall" ? kendallTauB(ex, x, y) : numericMethod === "spearman" ? spearmanTest(ex, x, y) : pearsonTest(ex, x, y);
      return { ...base, method: numericMethod, value: r.coefficient, pValue: r.pValue, n, reason: null };
    } catch (e) {
      return fail(numericMethod, n, e instanceof Error ? e.message : String(e));
    }
  }
  if (!an && !bn) {
    const la = rows.map((i) => labelAt(a, i)!);
    const lb = rows.map((i) => labelAt(b, i)!);
    const ca = [...new Set(la)].sort();
    const cb = [...new Set(lb)].sort();
    if (ca.length < 2 || cb.length < 2) return fail("cramers_v", n, "a column has a single level");
    const table = ca.map(() => cb.map(() => 0));
    la.forEach((v, k) => table[ca.indexOf(v)]![cb.indexOf(lb[k]!)]!++);
    try {
      const r = cramersV(ex, table);
      return { ...base, method: "cramers_v", value: r.v, pValue: r.pValue, n, reason: null };
    } catch (e) {
      return fail("cramers_v", n, e instanceof Error ? e.message : String(e));
    }
  }
  const [num, cat] = an ? [a, b] : [b, a];
  const x = rows.map((i) => numberAt(num, i)!);
  const labels = rows.map((i) => labelAt(cat, i)!);
  const levels = [...new Set(labels)].sort();
  if (levels.length < 2) return fail("correlation_ratio", n, "the category has a single level");
  if (levels.length === 2) {
    const bin = labels.map((l) => (l === levels[1] ? 1 : 0));
    if (n < 3 || x.every((v) => v === x[0])) return fail("point_biserial", n, "too few rows or constant column");
    const r = pearsonTest(ex, bin, x);
    return { ...base, method: "point_biserial", value: r.coefficient, pValue: r.pValue, n, reason: null };
  }
  const k = levels.length;
  if (n <= k) return fail("correlation_ratio", n, "not more rows than levels");
  const ids = labels.map((l) => levels.indexOf(l));
  const F = fClassifScores(ex, x, x.map(() => true), ids, ids.map(() => true), n, 1, k)[0]!;
  if (!Number.isFinite(F)) return fail("correlation_ratio", n, "constant within or across groups");
  // η² = SSB / SST = F(k−1) / (F(k−1) + n − k)
  const eta2 = (F * (k - 1)) / (F * (k - 1) + (n - k));
  return { ...base, method: "correlation_ratio", value: Math.sqrt(eta2), pValue: fSf(ex, F, k - 1, n - k), n, reason: null };
}

// ── VIF ──────────────────────────────────────────────────────────────────

/** Variance inflation factor of each numeric column, on complete rows (statsmodels with a constant). */
export function vifProfile(ex: EngineExports, ds: CanonicalDataset, columns?: string[]): { columns: string[]; vif: number[]; rows: number } {
  const want = columns ? new Set(columns) : null;
  const cols = ds.columns.filter((c) => isNumericProfileType(c) && (!want || want.has(c.meta.name) || want.has(c.meta.id)));
  if (cols.length < 2) throw new Error("VIF needs at least 2 numeric columns.");
  const X: number[] = [];
  let m = 0;
  for (let i = 0; i < ds.rowIds.length; i++) {
    const row = cols.map((c) => numberAt(c, i));
    if (row.some((v) => v === null)) continue;
    X.push(...(row as number[]));
    m++;
  }
  if (m <= cols.length) throw new Error(`VIF needs more complete rows (${m}) than columns (${cols.length}).`);
  return { columns: cols.map((c) => c.meta.name), vif: vif(ex, X, cols.length), rows: m };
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
