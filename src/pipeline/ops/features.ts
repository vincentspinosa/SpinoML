/** Row-wise features (Audit 01 MATH-*): aggregates across columns, vector operations, PCA scores. */
import type { ColumnData } from "../../dataset/types";
import * as p2 from "../../engine/prep2-api";
import { fitPca, transformPca, type PcaFitResult } from "../../engine/pca-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { gather, newColumn, numericOf, py, pyList, rebuild, schemaRemove, uniqueName } from "./util";

function rowMatrix(cols: ColumnData[], rows: number[]): { X: number[]; ok: boolean[] } {
  const num = cols.map(numericOf);
  const p = cols.length;
  const X = new Array<number>(rows.length * p);
  const ok = new Array<boolean>(rows.length * p);
  rows.forEach((i, r) => {
    for (let j = 0; j < p; j++) {
      X[r * p + j] = num[j]!.values[i]!;
      ok[r * p + j] = num[j]!.valid[i]!;
    }
  });
  return { X, ok };
}

const allRows = (n: number) => Array.from({ length: n }, (_, i) => i);

const REDUCE = Object.keys(p2.ROW_REDUCE) as p2.RowReduceKind[];
const PANDAS_REDUCE: Record<p2.RowReduceKind, string> = {
  sum: "sum(axis=1, min_count=1)",
  mean: "mean(axis=1)",
  std: "std(axis=1)",
  min: "min(axis=1)",
  max: "max(axis=1)",
  count: "count(axis=1)",
  l1: "abs().sum(axis=1, min_count=1)",
  l2: "pow(2).sum(axis=1, min_count=1).pow(0.5)",
};

const rowAggregate: OperationSpec = {
  id: "row_aggregate",
  version: 1,
  family: "math",
  label: "Row aggregate",
  doc: {
    summary: "One new column per chosen statistic across the selected columns of each row (missing cells skipped): sum, mean, std (sample), min, max, count of present values, L1 or L2 norm.",
    reference: "pandas DataFrame.sum / mean / std / min / max / count (axis=1)",
  },
  params: [
    { name: "stats", type: "list", items: "string", default: ["mean"], basic: true },
    { name: "prefix", type: "string", default: "row", doc: "New columns are named <prefix>_<stat>." },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    if ((p.stats as string[]).length === 0) throw new Error("Choose at least one statistic.");
    const n = ds.rowIds.length;
    const { X, ok } = rowMatrix(cols, allRows(n));
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const add = (p.stats as string[]).map((st) => {
      if (!REDUCE.includes(st as p2.RowReduceKind)) throw new Error(`Unknown row statistic "${st}" (${REDUCE.join(", ")}).`);
      const r = p2.rowReduce(ctx.exports, X, ok, n, cols.length, st as p2.RowReduceKind);
      const name = uniqueName(`${p.prefix}_${st}`, taken);
      taken.add(name);
      return st === "count"
        ? newColumn(`rowagg:${p.prefix}:${st}`, name, "Integer", r.values.map((v) => BigInt(Math.round(v))), r.valid)
        : newColumn(`rowagg:${p.prefix}:${st}`, name, "Float", r.values, r.valid);
    });
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", add]]) }) };
  },
  schemaEffect(schema, _cols, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    const add = (p.stats as string[]).map((st) => {
      const name = uniqueName(`${p.prefix}_${st}`, taken);
      taken.add(name);
      return { id: `rowagg:${p.prefix}:${st}`, name, type: st === "count" ? ("Integer" as const) : ("Float" as const) };
    });
    return { schema: { ...schema, columns: [...schema.columns, ...add] } };
  },
  codegen: (cols, p) => [`_cols = ${pyList(cols)}`, ...(p.stats as p2.RowReduceKind[]).map((st) => `df[${py(`${p.prefix}_${st}`)}] = df[_cols].${PANDAS_REDUCE[st]}`)],
};

const vectorOp: OperationSpec = {
  id: "vector_operation",
  version: 1,
  family: "math",
  label: "Vector operation between column groups",
  doc: {
    summary: "Treat two equally long groups of columns as vectors (A = the selected columns, B = 'columnsB', paired in order) and compute per row their dot product, L1 or L2 distance, or cosine similarity. Rows with a missing cell → missing.",
    formula: "dot = Σ aᵢbᵢ; L1 = Σ|aᵢ−bᵢ|; L2 = √Σ(aᵢ−bᵢ)²; cosine = dot / (‖a‖‖b‖)",
  },
  params: [
    { name: "columnsB", type: "columns", default: [], basic: true },
    { name: "operation", type: "enum", default: "cosine", choices: Object.keys(p2.ROW_PAIR), basic: true },
    { name: "name", type: "string", default: "vector_op" },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    const names = p.columnsB as string[];
    const bcols = names.map((nm) => ds.columns.find((c) => c.meta.name === nm || c.meta.id === nm) ?? (() => { throw new Error(`Column "${nm}" not found.`); })());
    if (bcols.length !== cols.length) throw new Error(`Group A has ${cols.length} columns and group B ${bcols.length}: they must have the same length.`);
    const n = ds.rowIds.length;
    const A = rowMatrix(cols, allRows(n));
    const B = rowMatrix(bcols, allRows(n));
    const r = p2.rowPairOp(ctx.exports, A.X, A.ok, B.X, B.ok, n, cols.length, p.operation as p2.RowPairKind);
    const name = uniqueName(p.name as string, ds.columns.map((c) => c.meta.name));
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", [newColumn(`vecop:${p.name}`, name, "Float", r.values, r.valid)]]]) }) };
  },
  schemaEffect(schema, _c, p) {
    const name = uniqueName(p.name as string, schema.columns.map((c) => c.name));
    return { schema: { ...schema, columns: [...schema.columns, { id: `vecop:${p.name}`, name, type: "Float" }] } };
  },
  codegen: (cols, p) => {
    const a = `df[${pyList(cols)}].to_numpy()`;
    const b = `df[${pyList(p.columnsB as string[])}].to_numpy()`;
    const expr = {
      dot: `(_a * _b).sum(axis=1)`,
      l1_distance: `np.abs(_a - _b).sum(axis=1)`,
      l2_distance: `np.sqrt(((_a - _b) ** 2).sum(axis=1))`,
      cosine: `(_a * _b).sum(axis=1) / (np.linalg.norm(_a, axis=1) * np.linalg.norm(_b, axis=1))`,
    }[p.operation as p2.RowPairKind];
    return [`_a, _b = ${a}, ${b}`, `df[${py(p.name as string)}] = ${expr}`];
  },
};

interface PcaState {
  fit: PcaFitResult;
  inputs: string[];
}

const pcaFeatures: OperationSpec = {
  id: "pca_features",
  version: 1,
  family: "math",
  label: "PCA components",
  doc: {
    summary: "Replace (or complement) the selected numeric columns by their principal-component scores, learned on training rows (centred, not scaled — scale first if units differ). Choose a number of components or a fraction of explained variance.",
    reference: "sklearn.decomposition.PCA(n_components, whiten, svd_solver='full')",
    notes: "Rows with a missing cell in the selection get missing scores; training rows with missing cells are left out of the fit.",
  },
  params: [
    { name: "mode", type: "enum", default: "integer", choices: ["integer", "variance_fraction"], basic: true },
    { name: "k", type: "int", default: 2, min: 1, dependsOn: { name: "mode", values: ["integer"] }, basic: true },
    { name: "fraction", type: "number", default: 0.95, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, doc: "Strictly between 0 and 1, as scikit-learn (every component: mode integer, k = the number of columns).", dependsOn: { name: "mode", values: ["variance_fraction"] } },
    { name: "whiten", type: "bool", default: false },
    { name: "keepOriginal", type: "bool", default: false },
    { name: "prefix", type: "string", default: "PC" },
  ],
  columns: { min: 2, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    const { X, ok } = rowMatrix(cols, ctx.fitRows);
    const p0 = cols.length;
    const complete: number[] = [];
    for (let r = 0; r < ctx.fitRows.length; r++) {
      let all = true;
      for (let j = 0; j < p0; j++) if (!ok[r * p0 + j] || !Number.isFinite(X[r * p0 + j]!)) all = false;
      if (all) for (let j = 0; j < p0; j++) complete.push(X[r * p0 + j]!);
    }
    if (complete.length / p0 < 2) throw new Error("PCA needs at least 2 complete training rows.");
    const spec = p.mode === "integer" ? { mode: "integer" as const, k: Math.min(p.k as number, p0, complete.length / p0) } : { mode: "variance_fraction" as const, fraction: p.fraction as number };
    const fit = fitPca(ctx.exports, complete, p0, spec);
    return { fit, inputs: cols.map((c) => c.meta.name) } satisfies PcaState;
  },
  async apply(ds, cols, p, state, ctx) {
    const st = state as PcaState;
    const n = ds.rowIds.length;
    const { X, ok } = rowMatrix(cols, allRows(n));
    const p0 = cols.length;
    const rowOk = allRows(n).map((r) => gather(ok, allRows(p0).map((j) => r * p0 + j)).every(Boolean) && allRows(p0).every((j) => Number.isFinite(X[r * p0 + j]!)));
    const idx = allRows(n).filter((r) => rowOk[r]);
    const Xc = idx.flatMap((r) => X.slice(r * p0, r * p0 + p0));
    const k = st.fit.nComponents;
    const scores = idx.length ? transformPca(ctx.exports, Xc, st.fit, p.whiten as boolean) : [];
    const taken = new Set(ds.columns.filter((c) => p.keepOriginal || !cols.includes(c)).map((c) => c.meta.name));
    const add: ColumnData[] = [];
    for (let c = 0; c < k; c++) {
      const vals = new Array<number>(n).fill(0);
      const valid = new Array<boolean>(n).fill(false);
      idx.forEach((r, t) => {
        vals[r] = scores[t * k + c]!;
        valid[r] = true;
      });
      const name = uniqueName(`${p.prefix}${c + 1}`, taken);
      taken.add(name);
      add.push(newColumn(`pca:${p.prefix}:${c + 1}`, name, "Float", vals, valid));
    }
    return {
      dataset: await rebuild(ds, { insertAfter: new Map([["", add]]), ...(p.keepOriginal ? {} : { remove: new Set(cols.map((c) => c.meta.id)) }) }),
      diagnostics: { explainedVarianceRatio: st.fit.explainedVarianceRatio, nComponents: k },
    };
  },
  schemaEffect(schema, cols, p) {
    const next = p.keepOriginal ? schema : schemaRemove(schema, cols.map((c) => c.id));
    if (p.mode !== "integer") return { schema: next, warnings: ["The number of components is known after fitting."] };
    const k = Math.min(p.k as number, cols.length);
    const taken = new Set(next.columns.map((c) => c.name));
    const add = Array.from({ length: k }, (_, c) => {
      const name = uniqueName(`${p.prefix}${c + 1}`, taken);
      taken.add(name);
      return { id: `pca:${p.prefix}:${c + 1}`, name, type: "Float" as const };
    });
    return { schema: { ...next, columns: [...next.columns, ...add] } };
  },
  codegen: (cols, p) => [
    "from sklearn.decomposition import PCA",
    `_cols = ${pyList(cols)}`,
    `_ok = df[_cols].notna().all(axis=1)`,
    `_pca = PCA(n_components=${p.mode === "integer" ? p.k : p.fraction}, whiten=${p.whiten ? "True" : "False"}, svd_solver="full").fit(df.loc[is_train & _ok, _cols])`,
    `_z = pd.DataFrame(_pca.transform(df.loc[_ok, _cols]), index=df.index[_ok], columns=[f${py(`${p.prefix}{i + 1}`)} for i in range(_pca.n_components_)])`,
    ...(p.keepOriginal ? [] : ["df = df.drop(columns=_cols)"]),
    "df = df.join(_z)",
  ],
};

export const featureOps: OperationSpec[] = [rowAggregate, vectorOp, pcaFeatures];
