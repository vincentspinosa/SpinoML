/**
 * Feature selection (Audit 01 SEL-*), fitted on training rows only. The
 * target is found by role (never selected as a feature). Selection removes
 * the dropped columns; apply on new data removes the same columns by name.
 */
import type { ColumnData } from "../../dataset/types";
import * as fs from "../../engine/feature-select-api";
import { adjustPValues, chi2Sf, fSf, pearsonTest, StatsUndefinedError } from "../../engine/stats-api";
import * as p2 from "../../engine/prep2-api";
import type { OperationSpec, OpContext } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { quantileType7 } from "../../engine/api";
import { gather, numericOf, pyList, rebuild, sortedValid, stringsOf } from "./util";

function matrix(cols: ColumnData[], rows: number[]): { X: number[]; ok: boolean[] } {
  const num = cols.map(numericOf);
  const k = cols.length;
  const X: number[] = new Array(rows.length * k);
  const ok: boolean[] = new Array(rows.length * k);
  rows.forEach((i, r) => {
    for (let j = 0; j < k; j++) {
      X[r * k + j] = num[j]!.values[i]!;
      ok[r * k + j] = num[j]!.valid[i]!;
    }
  });
  return { X, ok };
}

/** Drop the columns named in state.dropped (portable across datasets). */
async function applyDrop(ds: Parameters<OperationSpec["apply"]>[0], state: unknown) {
  const dropped = new Set((state as { dropped: string[] }).dropped);
  const remove = new Set(ds.columns.filter((c) => dropped.has(c.meta.name)).map((c) => c.meta.id));
  return { dataset: await rebuild(ds, { remove }), diagnostics: state as Record<string, unknown> };
}

function targetColumn(ds: Parameters<OperationSpec["apply"]>[0], ctx: OpContext): ColumnData {
  const t = ds.columns.filter((c) => ctx.roles[c.meta.id] === "target");
  if (t.length !== 1) throw new Error(`Needs exactly one target column (role), found ${t.length}.`);
  return t[0]!;
}

const varianceThreshold: OperationSpec = {
  id: "variance_threshold",
  version: 1,
  family: "select",
  label: "Drop low-variance features",
  doc: { summary: "Drop features whose training variance is not above a threshold (0 = constant columns).", formula: "keep if Var(x) > threshold (population variance)", reference: "sklearn.feature_selection.VarianceThreshold" },
  params: [{ name: "threshold", type: "number", default: fs.FACTORY_FEATURE_SELECT.varianceThreshold, min: 0, basic: true }],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    const { X, ok } = matrix(cols, ctx.fitRows);
    const r = fs.varianceThreshold(ctx.exports, X, ok, ctx.fitRows.length, cols.length, p.threshold as number);
    return { dropped: cols.filter((_, j) => !r.keep[j]).map((c) => c.meta.name), variances: Object.fromEntries(cols.map((c, j) => [c.meta.name, r.variances[j]])) };
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect: (schema) => ({ schema, warnings: ["Dropped columns are known after the run."] }),
  codegen: (cols, p) => [
    "from sklearn.feature_selection import VarianceThreshold",
    `_cols = ${pyList(cols)}`,
    `_s = VarianceThreshold(${p.threshold}).fit(df.loc[is_train, _cols])`,
    "df = df.drop(columns=[c for c, k in zip(_cols, _s.get_support()) if not k])",
  ],
};

/** |r| between two columns on rows where both are present (Wasm Pearson). */
function absR(ctx: OpContext, a: { values: number[]; valid: boolean[] }, b: { values: number[]; valid: boolean[] }, rows: number[]): number {
  const both = rows.filter((i) => a.valid[i] && b.valid[i]);
  if (both.length < 3) return 0;
  try {
    return Math.abs(pearsonTest(ctx.exports, both.map((i) => a.values[i]!), both.map((i) => b.values[i]!)).coefficient);
  } catch (e) {
    if (e instanceof StatsUndefinedError) return 0;
    throw e;
  }
}

const correlationFilter: OperationSpec = {
  id: "correlation_filter",
  version: 1,
  family: "select",
  label: "Drop highly correlated features",
  doc: {
    summary: "For every pair of features with |r| above the threshold (training rows), drop one: the one LESS correlated with the target when a target exists, otherwise the later column.",
    formula: "Pairs processed from the highest |r|; the target is never a candidate (role).",
  },
  params: [{ name: "threshold", type: "number", default: fs.FACTORY_FEATURE_SELECT.corrThreshold, min: 0, max: 1, basic: true }],
  columns: { min: 2, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const num = cols.map(numericOf);
    const rows = ctx.fitRows;
    const t = ds.columns.find((c) => ctx.roles[c.meta.id] === "target" && NUMERIC_TYPES.includes(c.meta.storedType));
    const tn = t ? numericOf(t) : null;
    const relevance = cols.map((_, j) => (tn ? absR(ctx, num[j]!, tn, rows) : 0));
    const pairs: Array<{ a: number; b: number; r: number }> = [];
    for (let a = 0; a < cols.length; a++) for (let b = a + 1; b < cols.length; b++) {
      const r = absR(ctx, num[a]!, num[b]!, rows);
      if (r > (p.threshold as number)) pairs.push({ a, b, r });
    }
    pairs.sort((x, y) => y.r - x.r || x.a - y.a || x.b - y.b);
    const dropped = new Set<number>();
    const reasons: string[] = [];
    for (const { a, b, r } of pairs) {
      if (dropped.has(a) || dropped.has(b)) continue;
      const drop = tn ? (relevance[a]! >= relevance[b]! ? b : a) : b;
      dropped.add(drop);
      reasons.push(`${cols[drop]!.meta.name} (|r| = ${r.toFixed(3)} with ${cols[drop === a ? b : a]!.meta.name})`);
    }
    return { dropped: [...dropped].map((j) => cols[j]!.meta.name), reasons, targetAware: !!tn };
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect: (schema) => ({ schema, warnings: ["Dropped columns are known after the run."] }),
  codegen: (cols, p) => [
    `_cols = ${pyList(cols)}`,
    `_c = df.loc[is_train, _cols].corr().abs()  # then drop one column of each pair above ${p.threshold} (the one less correlated with the target)`,
  ],
};

const selectUnivariate: OperationSpec = {
  id: "select_univariate",
  version: 1,
  family: "select",
  label: "Univariate selection",
  doc: {
    summary: "Score each feature against the target on training rows — F-test (regression / classification), χ² (non-negative counts vs classes) or mutual information (k-nearest-neighbour estimator) — and keep the k best, a percentile, or (F and χ², which have p-values) those passing an FPR / FDR (Benjamini–Hochberg) / FWE (Bonferroni) test.",
    reference: "sklearn.feature_selection.f_regression / f_classif / chi2 / mutual_info_regression / mutual_info_classif + SelectKBest / SelectPercentile / SelectFpr / SelectFdr / SelectFwe",
    notes: "Mutual information is computed without sklearn's 1e-10 random jitter; it matches sklearn on data without ties. Its cost grows with the square of the training rows.",
  },
  params: [
    { name: "score", type: "enum", default: "f_regression", choices: ["f_regression", "f_classif", "chi2", "mutual_info_regression", "mutual_info_classif"], basic: true },
    { name: "mode", type: "enum", default: "k_best", choices: ["k_best", "percentile", "fpr", "fdr", "fwe"], basic: true },
    { name: "k", type: "int", default: fs.FACTORY_FEATURE_SELECT.selectK, min: 1, dependsOn: { name: "mode", values: ["k_best"] }, basic: true },
    { name: "percentile", type: "number", default: fs.FACTORY_FEATURE_SELECT.selectPercentile, min: 0, max: 100, dependsOn: { name: "mode", values: ["percentile"] } },
    { name: "alpha", type: "number", default: 0.05, min: 0, max: 1, dependsOn: { name: "mode", values: ["fpr", "fdr", "fwe"] } },
    { name: "nNeighbors", type: "int", default: 3, min: 1, dependsOn: { name: "score", values: ["mutual_info_regression", "mutual_info_classif"] } },
    { name: "discreteFeatures", type: "bool", default: false, dependsOn: { name: "score", values: ["mutual_info_regression", "mutual_info_classif"] } },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const t = targetColumn(ds, ctx);
    const rows = ctx.fitRows.filter((i) => t.valid[i]);
    const { X, ok } = matrix(cols, rows);
    const k = cols.length;
    let scores: number[];
    let d1 = NaN;
    let d2 = NaN;
    let pvalues: number[] | null = null;
    const classIds = () => {
      const labels = gather(stringsOf(t), rows);
      const classes = [...new Set(labels)].sort();
      return { ids: labels.map((v) => classes.indexOf(v)), c: classes.length };
    };
    // Every score needs complete rows (as scikit-learn): the F-tests' p-values use the number of rows.
    if (ok.some((v) => !v)) throw new Error(`${p.score} needs features without missing values on training rows: impute first.`);
    if (rows.length < 3) throw new Error(`${p.score} needs at least 3 training rows (${rows.length} here).`);
    if (p.score === "chi2") {
      const { ids, c } = classIds();
      scores = p2.chi2Scores(ctx.exports, X, rows.length, k, ids, c);
      d1 = c - 1;
      pvalues = scores.map((s) => (Number.isFinite(s) ? chi2Sf(ctx.exports, s, d1) : NaN));
    } else if (p.score === "mutual_info_regression" || p.score === "mutual_info_classif") {
      const classif = p.score === "mutual_info_classif";
      const y = classif ? classIds().ids : gather(numericOf(t).values, rows);
      scores = cols.map((_, j) => p2.mutualInfo(ctx.exports, rows.map((_, r) => X[r * k + j]!), y, p.nNeighbors as number, p.discreteFeatures as boolean, classif));
      if (p.mode === "fpr" || p.mode === "fdr" || p.mode === "fwe") throw new Error("Mutual information has no p-value: use k best or percentile.");
    } else if (p.score === "f_regression") {
      const y = numericOf(t);
      scores = fs.fRegressionScores(ctx.exports, X, ok, gather(y.values, rows), rows.map(() => true), rows.length, k);
      d1 = 1;
      d2 = rows.length - 2;
    } else {
      const labels = gather(stringsOf(t), rows);
      const classes = [...new Set(labels)].sort();
      const ids = labels.map((v) => classes.indexOf(v));
      scores = fs.fClassifScores(ctx.exports, X, ok, ids, rows.map(() => true), rows.length, k, classes.length);
      d1 = classes.length - 1;
      d2 = rows.length - classes.length;
    }
    pvalues ??= scores.map((f) => (Number.isFinite(f) ? fSf(ctx.exports, f, d1, d2) : f === Infinity ? 0 : 1));
    const pv = pvalues;
    const order = scores.map((s, j) => ({ s: Number.isNaN(s) ? -Infinity : s, j })).sort((a, b) => b.s - a.s || a.j - b.j);
    let keep: Set<number>;
    switch (p.mode) {
      case "k_best":
        keep = new Set(order.slice(0, Math.min(p.k as number, k)).map((o) => o.j));
        break;
      case "percentile": {
        // scikit-learn's SelectPercentile: scores above the linear (100 − p)th percentile of the scores,
        // then tied scores at that threshold (in column order) up to int(n · p / 100) features.
        const pc = p.percentile as number;
        if (pc >= 100) keep = new Set(order.map((o) => o.j));
        else if (pc <= 0) keep = new Set();
        else {
          const clean = scores.map((x) => (Number.isNaN(x) ? -Number.MAX_VALUE : x));
          const thr = quantileType7(ctx.exports, sortedValid(ctx.exports, clean, clean.map(() => true)), (100 - pc) / 100);
          keep = new Set(clean.map((x, j) => (x > thr ? j : -1)).filter((j) => j >= 0));
          const room = Math.floor((k * pc) / 100) - keep.size;
          clean.map((x, j) => (x === thr ? j : -1)).filter((j) => j >= 0).slice(0, Math.max(0, room)).forEach((j) => keep.add(j));
        }
        break;
      }
      case "fpr":
        keep = new Set(pv.map((x, j) => (x < (p.alpha as number) ? j : -1)).filter((j) => j >= 0));
        break;
      case "fwe":
        keep = new Set(pv.map((x, j) => (x < (p.alpha as number) / k ? j : -1)).filter((j) => j >= 0));
        break;
      default: {
        const adj = adjustPValues(ctx.exports, pv, "bh", p.alpha as number);
        keep = new Set(adj.reject.map((r, j) => (r ? j : -1)).filter((j) => j >= 0));
      }
    }
    return {
      dropped: cols.filter((_, j) => !keep.has(j)).map((c) => c.meta.name),
      scores: Object.fromEntries(cols.map((c, j) => [c.meta.name, scores[j]])),
      pValues: String(p.score).startsWith("mutual_info") ? null : Object.fromEntries(cols.map((c, j) => [c.meta.name, pv[j]])),
      df: [d1, d2],
    };
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect: (schema) => ({ schema, warnings: ["Kept columns are known after the run."] }),
  codegen: (cols, p) => [
    `from sklearn.feature_selection import ${p.score}, ${{ k_best: "SelectKBest", percentile: "SelectPercentile", fpr: "SelectFpr", fdr: "SelectFdr", fwe: "SelectFwe" }[p.mode as string]}`,
    `_cols = ${pyList(cols)}`,
    `_s = ${{ k_best: "SelectKBest", percentile: "SelectPercentile", fpr: "SelectFpr", fdr: "SelectFdr", fwe: "SelectFwe" }[p.mode as string]}(${String(p.score).startsWith("mutual_info") ? `lambda X, y: ${p.score}(X, y, n_neighbors=${p.nNeighbors}, discrete_features=${p.discreteFeatures ? "True" : "False"}, random_state=0)` : p.score}, ${p.mode === "k_best" ? `k=${p.k}` : p.mode === "percentile" ? `percentile=${p.percentile}` : `alpha=${p.alpha}`}).fit(df.loc[is_train, _cols], df.loc[is_train, TARGET])`,
    "df = df.drop(columns=[c for c, k in zip(_cols, _s.get_support()) if not k])",
  ],
};

export const selectOps: OperationSpec[] = [varianceThreshold, correlationFilter, selectUnivariate];

