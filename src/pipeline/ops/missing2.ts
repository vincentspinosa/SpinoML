/** Model-based and group-wise imputation (Phase 5 part 2). */
import type { ColumnData } from "../../dataset/types";
import * as pre from "../../engine/preprocess-api";
import { knnImpute } from "../../engine/prep2-api";
import { fitLinearSvd, predictLinear } from "../../engine/linear-api";
import { quantileType7 } from "../../engine/api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { floatColumn, gather, numericOf, py, pyList, rebuild, schemaReplaceType, sortedValid, stringsOf } from "./util";

function matrixOf(cols: ColumnData[], rows: number[]): { X: number[]; ok: boolean[] } {
  const num = cols.map(numericOf);
  const p = cols.length;
  const X: number[] = new Array(rows.length * p);
  const ok: boolean[] = new Array(rows.length * p);
  rows.forEach((i, r) => {
    for (let j = 0; j < p; j++) {
      X[r * p + j] = num[j]!.values[i]!;
      ok[r * p + j] = num[j]!.valid[i]!;
    }
  });
  return { X, ok };
}

function filledSchema(schema: Parameters<OperationSpec["schemaEffect"]>[0], ids: string[]) {
  const set = new Set(ids);
  const s = schemaReplaceType(schema, ids, "Float");
  return { ...s, columns: s.columns.map((c) => (set.has(c.id) ? { ...c, missingPct: 0 } : c)) };
}

function colMeans(ex: Parameters<typeof pre.fitImputeStat>[0], cols: ColumnData[], rows: number[]): number[] {
  return cols.map((c) => {
    const { values, valid } = numericOf(c);
    const v = gather(values, rows);
    const ok = gather(valid, rows);
    if (!ok.some(Boolean)) throw new Error(`Column "${c.meta.name}" has no training value.`);
    return pre.fitImputeStat(ex, v, ok, "mean");
  });
}

interface KnnState {
  F: number[];
  vf: boolean[];
  m: number;
  means: number[];
}

const knn: OperationSpec = {
  id: "impute_knn",
  version: 1,
  family: "missing",
  label: "KNN imputation",
  doc: {
    summary: "Fill each missing value with the (weighted) mean of the k most similar training rows that have the value, using a NaN-aware Euclidean distance over the selected columns.",
    formula: "d(x, y) = √(p / n_common · Σ_common (x − y)²); no donor → training column mean",
    reference: "sklearn.impute.KNNImputer(n_neighbors, weights, metric='nan_euclidean')",
    notes: "The fitted pipeline stores the training rows of the selected columns (needed for new data).",
  },
  params: [
    { name: "k", type: "int", default: 5, min: 1, basic: true },
    { name: "weights", type: "enum", default: "uniform", choices: ["uniform", "distance"] },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, _p, ctx): KnnState {
    const { X, ok } = matrixOf(cols, ctx.fitRows);
    return { F: X, vf: ok, m: ctx.fitRows.length, means: colMeans(ctx.exports, cols, ctx.fitRows) };
  },
  async apply(ds, cols, p, state, ctx) {
    const st = state as KnnState;
    const rows = ds.rowIds.map((_, i) => i);
    const { X, ok } = matrixOf(cols, rows);
    const n = rows.length;
    const k = cols.length;
    const r = knnImpute(ctx.exports, st.F, st.vf, st.m, X, ok, n, k, p.k as number, p.weights as "uniform" | "distance", st.means);
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, j) => {
      replace.set(c.meta.id, floatColumn(c.meta, rows.map((i) => r.values[i * k + j]!), rows.map(() => true)));
    });
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => ({ schema: filledSchema(schema, cols.map((c) => c.id)) }),
  codegen: (cols, p) => [
    "from sklearn.impute import KNNImputer",
    `_cols = ${pyList(cols)}`,
    `_t = KNNImputer(n_neighbors=${p.k}, weights=${py(p.weights as string)}).fit(df.loc[is_train, _cols])`,
    "df[_cols] = _t.transform(df[_cols])",
  ],
};

interface IterState {
  means: number[];
  sequence: Array<{ feat: number; coef: number[]; intercept: number }>;
}

/** Apply the stored round-robin sequence to a filled matrix (n×p) in place. */
function replay(ex: Parameters<typeof predictLinear>[0], X: number[], miss: boolean[], n: number, p: number, st: IterState): void {
  for (const step of st.sequence) {
    const rows = [];
    for (let i = 0; i < n; i++) if (miss[i * p + step.feat]) rows.push(i);
    if (!rows.length) continue;
    const others: number[] = [];
    for (const i of rows) for (let j = 0; j < p; j++) if (j !== step.feat) others.push(X[i * p + j]!);
    const pred = predictLinear(ex, others, step.coef, step.intercept);
    rows.forEach((i, r) => {
      X[i * p + step.feat] = pred[r]!;
    });
  }
}

const iterative: OperationSpec = {
  id: "impute_iterative",
  version: 1,
  family: "missing",
  label: "Iterative (MICE) imputation",
  doc: {
    summary: "Start from the training means, then repeatedly predict each column's missing values from the other columns with a ridge regression fitted on training rows (round-robin, fewest-missing first).",
    formula: "max_iter rounds × one ridge model per column; the whole sequence is stored and replayed on new data",
    reference: "sklearn.impute.IterativeImputer(estimator=Ridge(alpha), max_iter, imputation_order='ascending', initial_strategy='mean')",
    notes: "Deterministic (no posterior sampling). scikit-learn's default estimator is BayesianRidge; SpinoML uses Ridge(alpha).",
  },
  params: [
    { name: "maxIter", type: "int", default: 10, min: 1, max: 100, basic: true },
    { name: "alpha", type: "number", default: 1, min: 0, doc: "Ridge penalty of each per-column model." },
    { name: "order", type: "enum", default: "ascending", choices: ["ascending", "descending", "roman"] },
  ],
  columns: { min: 2, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, p, ctx): IterState {
    const ex = ctx.exports;
    const rows = ctx.fitRows;
    const pcol = cols.length;
    const n = rows.length;
    const { X, ok } = matrixOf(cols, rows);
    const means = colMeans(ex, cols, rows);
    const miss = ok.map((v) => !v);
    for (let i = 0; i < n; i++) for (let j = 0; j < pcol; j++) if (miss[i * pcol + j]) X[i * pcol + j] = means[j]!;
    const counts = cols.map((_, j) => rows.reduce((s, _r, i) => s + (miss[i * pcol + j] ? 1 : 0), 0));
    let order = cols.map((_, j) => j);
    if (p.order === "ascending") order = [...order].sort((a, b) => counts[a]! - counts[b]! || a - b);
    // scikit-learn: "descending" is the stable ascending order reversed, so tied columns go in DESCENDING index order.
    if (p.order === "descending") order = [...order].sort((a, b) => counts[b]! - counts[a]! || b - a);
    const sequence: IterState["sequence"] = [];
    for (let it = 0; it < (p.maxIter as number); it++) {
      for (const feat of order) {
        const obs: number[] = [];
        for (let i = 0; i < n; i++) if (!miss[i * pcol + feat]) obs.push(i);
        const Xo: number[] = [];
        const yo: number[] = [];
        for (const i of obs) {
          for (let j = 0; j < pcol; j++) if (j !== feat) Xo.push(X[i * pcol + j]!);
          yo.push(X[i * pcol + feat]!);
        }
        const fit = fitLinearSvd(ex, Xo, yo, pcol - 1, { alpha: p.alpha as number, fitIntercept: true });
        const step = { feat, coef: fit.coef, intercept: fit.intercept };
        sequence.push(step);
        replay(ex, X, miss, n, pcol, { means, sequence: [step] });
      }
    }
    return { means, sequence };
  },
  async apply(ds, cols, _p, state, ctx) {
    const st = state as IterState;
    const rows = ds.rowIds.map((_, i) => i);
    const pcol = cols.length;
    const { X, ok } = matrixOf(cols, rows);
    const miss = ok.map((v) => !v);
    for (let i = 0; i < rows.length; i++) for (let j = 0; j < pcol; j++) if (miss[i * pcol + j]) X[i * pcol + j] = st.means[j]!;
    replay(ctx.exports, X, miss, rows.length, pcol, st);
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, j) => replace.set(c.meta.id, floatColumn(c.meta, rows.map((i) => X[i * pcol + j]!), rows.map(() => true))));
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => ({ schema: filledSchema(schema, cols.map((c) => c.id)) }),
  codegen: (cols, p) => [
    "from sklearn.experimental import enable_iterative_imputer  # noqa: F401",
    "from sklearn.impute import IterativeImputer",
    "from sklearn.linear_model import Ridge",
    `_cols = ${pyList(cols)}`,
    `_t = IterativeImputer(estimator=Ridge(alpha=${p.alpha}), max_iter=${p.maxIter}, tol=0, imputation_order=${py(p.order as string)}).fit(df.loc[is_train, _cols])`,
    "df[_cols] = _t.transform(df[_cols])",
  ],
};

interface GroupState {
  global: number | string;
  byGroup: Record<string, number | string>;
}

const groupImpute: OperationSpec = {
  id: "impute_group",
  version: 1,
  family: "missing",
  label: "Group-wise imputation",
  doc: {
    summary: "Fill missing values with the training mean, median or most frequent value of the row's group (e.g. per site); groups unseen in training use the overall training value.",
    reference: "df.groupby(g)[c].transform('mean') learned on training rows",
  },
  params: [
    { name: "groupBy", type: "column", default: null, nullable: true, basic: true },
    { name: "strategy", type: "enum", default: "mean", choices: ["mean", "median", "most_frequent"], basic: true },
  ],
  columns: { min: 1, types: ["Integer", "Float", "Categorical", "Text"] },
  kind: "fitted",
  fit(ds, cols, p, ctx): GroupState[] {
    const g = ds.columns.find((c) => c.meta.id === p.groupBy || c.meta.name === p.groupBy);
    if (!g) throw new Error("Choose the group column.");
    const gk = stringsOf(g);
    return cols.map((c) => {
      const numeric = NUMERIC_TYPES.includes(c.meta.storedType) && c.meta.storedType !== "Boolean";
      if (!numeric && p.strategy !== "most_frequent") throw new Error(`"${p.strategy}" needs a numeric column; "${c.meta.name}" is ${c.meta.storedType}.`);
      const stat = (rows: number[]): number | string | null => {
        if (p.strategy === "most_frequent") {
          const s = stringsOf(c);
          const cnt = new Map<string, number>();
          for (const i of rows) if (c.valid[i]) cnt.set(s[i]!, (cnt.get(s[i]!) ?? 0) + 1);
          let best: string | null = null;
          let bc = -1;
          // Ties → the smallest value (pandas s.mode().min(), the exported code): numerically for numbers
          // (comparing their text is wrong: "-0.02" < "-0.05").
          const less = (a: string, b: string) => (numeric ? Number(a) < Number(b) : a < b);
          for (const [v, n] of cnt) if (n > bc || (n === bc && less(v, best!))) [best, bc] = [v, n];
          return best === null ? null : numeric ? Number(best) : best;
        }
        const { values, valid } = numericOf(c);
        const v = gather(values, rows);
        const ok = gather(valid, rows);
        if (!ok.some(Boolean)) return null;
        if (p.strategy === "mean") return pre.fitImputeStat(ctx.exports, v, ok, "mean");
        return quantileType7(ctx.exports, sortedValid(ctx.exports, v, ok), 0.5);
      };
      const global = stat(ctx.fitRows);
      if (global === null) throw new Error(`Column "${c.meta.name}" has no training value.`);
      const groups = new Map<string, number[]>();
      for (const i of ctx.fitRows) {
        if (!g.valid[i]) continue; // a missing key is no group (pandas groupby): such rows get the overall value
        const k = gk[i]!;
        const l = groups.get(k) ?? [];
        l.push(i);
        groups.set(k, l);
      }
      const byGroup: Record<string, number | string> = {};
      for (const [k, rows] of groups) {
        const v = stat(rows);
        if (v !== null) byGroup[k] = v;
      }
      return { global, byGroup };
    });
  },
  async apply(ds, cols, p, state) {
    const st = state as GroupState[];
    const g = ds.columns.find((c) => c.meta.id === p.groupBy || c.meta.name === p.groupBy);
    if (!g) throw new Error("Group column not found.");
    const gk = stringsOf(g);
    const replace = new Map<string, ColumnData>();
    cols.forEach((c, j) => {
      const fillFor = (i: number) => {
        if (!g.valid[i]) return st[j]!.global;
        return st[j]!.byGroup[gk[i]!] ?? st[j]!.global;
      };
      if (typeof st[j]!.global === "number" && c.meta.storedType !== "Boolean") {
        const { values, valid } = numericOf(c);
        replace.set(c.meta.id, floatColumn(c.meta, values.map((v, i) => (valid[i] ? v : (fillFor(i) as number))), valid.map(() => true)));
      } else {
        const s = stringsOf(c);
        const values = s.map((v, i) => (c.valid[i] ? v : String(fillFor(i))));
        replace.set(c.meta.id, { meta: c.meta.categories ? { ...c.meta, categories: [...new Set([...c.meta.categories, ...values])] } : c.meta, values, valid: c.valid.map(() => true) });
      }
    });
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => ({
    schema: { ...schema, columns: schema.columns.map((c) => (cols.some((x) => x.id === c.id) ? { ...c, missingPct: 0, type: c.type === "Integer" ? ("Float" as const) : c.type } : c)) },
  }),
  codegen: (cols, p) =>
    cols.map((c) => {
      const agg = p.strategy === "most_frequent" ? "lambda s: s.mode().min()" : py(p.strategy as string);
      return `_m = df[is_train].groupby(${py(String(p.groupBy))})[${py(c)}].agg(${agg}); df[${py(c)}] = df[${py(c)}].fillna(df[${py(String(p.groupBy))}].map(_m)).fillna(df.loc[is_train, ${py(c)}].${p.strategy === "most_frequent" ? "mode().min()" : `${p.strategy}()`})`;
    }),
};

export const missingOps2: OperationSpec[] = [knn, iterative, groupImpute];
