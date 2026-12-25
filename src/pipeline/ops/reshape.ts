/** Reshaping and aggregation (Audit 01 STRUCT-07…10), plus fitted group statistics. */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { groupByAggregate, type AggOp } from "../../preprocessing/ops/groupby";
import { meltLonger, pivotWider, type PivotAggregation } from "../../preprocessing/ops/pivot";
import { apiMax, apiMean, apiMedian, apiMin, apiSampleStd, apiSampleVar, apiSum } from "../../preprocessing/ops/agg-wasm";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { derivedId, floatColumn, newColumn, numericOf, py, pyList, rebuild, schemaInsertAfter, stringsOf, uniqueName } from "./util";

/** Same dataset id / version chain as `parent` (pipeline invariant). */
async function rekey(parent: CanonicalDataset, out: CanonicalDataset): Promise<CanonicalDataset> {
  return createDataset({
    id: parent.id,
    columns: out.columns,
    rowCount: out.rowIds.length,
    rowIds: out.rowIds,
    parentFingerprint: parent.fingerprint,
    version: parent.version + 1,
    ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}),
  });
}

const AGGS: AggOp[] = ["count", "sum", "mean", "median", "min", "max", "std", "var", "first", "last", "nunique", "quantile", "mode"];

const groupBy: OperationSpec = {
  id: "group_by",
  version: 1,
  family: "structure",
  label: "Group and aggregate",
  doc: {
    summary: "One row per combination of the key columns, with aggregates of the selected columns: count, sum, mean, median, min, max, std, var, first, last, nunique, quantile, mode. Rows with a missing key are dropped (reported).",
    reference: "pandas.DataFrame.groupby(keys, sort=False).agg(...)",
    notes: "Mixes rows: place it before the split.",
  },
  params: [
    { name: "keys", type: "columns", default: [], basic: true, doc: "Key column names." },
    { name: "aggregations", type: "list", items: "string", default: ["mean"], basic: true, doc: "Aggregates applied to every selected column." },
    { name: "q", type: "number", default: 0.5, min: 0, max: 1, doc: "Level for quantile." },
  ],
  columns: { min: 1 },
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, cols, p, _s, ctx) {
    const aggs = p.aggregations as string[];
    for (const a of aggs) if (!AGGS.includes(a as AggOp)) throw new Error(`Unknown aggregation "${a}" (${AGGS.join(", ")}).`);
    const r = await groupByAggregate(
      ds,
      {
        keys: p.keys as string[],
        aggregations: cols.flatMap((c) => aggs.map((op) => ({ column: c.meta.name, op: op as AggOp, q: p.q as number }))),
        dropMissingKeys: true,
      },
      ctx.exports,
    );
    return { dataset: await rekey(ds, r.dataset), diagnostics: { groups: r.dataset.rowIds.length, droppedMissingKeyRows: r.droppedMissingKeyRows } };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["Output columns: the keys and <column>_<aggregate>."] }),
  codegen: (cols, p) => [
    `df = df.dropna(subset=${pyList(p.keys as string[])}).groupby(${pyList(p.keys as string[])}, sort=False)[${pyList(cols)}].agg(${JSON.stringify(p.aggregations)}).reset_index()`,
    "df.columns = ['_'.join(c).rstrip('_') if isinstance(c, tuple) else c for c in df.columns]",
  ],
};

const STATS = ["mean", "median", "sum", "min", "max", "std", "var", "count", "first", "last", "nunique", "mode", "quantile"] as const;

/** Group statistics computed here (first / last in row order, distinct count, smallest mode, linear quantile). */
function extraStat(xs: number[], stat: string, q: number): number | undefined {
  if (stat === "nunique") return new Set(xs.map((x) => (Object.is(x, -0) ? 0 : x))).size;
  if (!xs.length) return undefined;
  if (stat === "first") return xs[0];
  if (stat === "last") return xs[xs.length - 1];
  const sorted = [...xs].sort((a, b) => a - b);
  if (stat === "mode") {
    let best = sorted[0]!;
    let bestN = 0;
    for (let i = 0; i < sorted.length; ) {
      let j = i;
      while (j < sorted.length && sorted[j] === sorted[i]) j++;
      if (j - i > bestN) {
        bestN = j - i;
        best = sorted[i]!;
      }
      i = j;
    }
    return best;
  }
  const h = (sorted.length - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.ceil(h);
  return lo === hi ? sorted[lo]! : sorted[lo]! + (h - lo) * (sorted[hi]! - sorted[lo]!);
}

const groupStats: OperationSpec = {
  id: "group_stats",
  version: 1,
  family: "structure",
  label: "Group statistics (per row)",
  doc: {
    summary: "Add, on every row, a statistic of the selected columns over the row's group, computed on TRAINING rows only (no test information leaks into features). Groups unseen in training → missing.",
    reference: "df.groupby(g)[c].transform(stat) learned on training rows",
  },
  params: [
    { name: "groupBy", type: "column", default: null, nullable: true, basic: true },
    { name: "stat", type: "enum", default: "mean", choices: [...STATS], basic: true },
    { name: "q", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "stat", values: ["quantile"] }, basic: true, doc: "Level of the quantile (linear interpolation)." },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const g = ds.columns.find((c) => c.meta.id === p.groupBy || c.meta.name === p.groupBy);
    if (!g) throw new Error("Choose the group column.");
    const gk = stringsOf(g);
    const groups = new Map<string, number[]>();
    for (const i of ctx.fitRows) {
      if (!g.valid[i]) continue;
      const l = groups.get(gk[i]!) ?? [];
      l.push(i);
      groups.set(gk[i]!, l);
    }
    return cols.map((c) => {
      const { values, valid } = numericOf(c);
      const out: Record<string, number> = {};
      for (const [k, rows] of groups) {
        const finite = rows.filter((i) => valid[i] && Number.isFinite(values[i]!)).map((i) => values[i]!);
        if (["first", "last", "nunique", "mode", "quantile"].includes(p.stat as string)) {
          const v = extraStat(finite, p.stat as string, (p.q as number | undefined) ?? 0.5);
          if (v !== undefined) out[k] = v;
          continue;
        }
        if (p.stat === "count" || (p.stat === "sum" && !finite.length)) {
          out[k] = p.stat === "count" ? finite.length : 0; // the sum of no values is 0 (pandas)
          continue;
        }
        if (!finite.length || ((p.stat === "std" || p.stat === "var") && finite.length < 2)) continue;
        const ex = ctx.exports;
        out[k] = { mean: apiMean, median: apiMedian, sum: apiSum, min: apiMin, max: apiMax, std: apiSampleStd, var: apiSampleVar }[p.stat as "mean"](ex, finite);
      }
      return out;
    });
  },
  async apply(ds, cols, p, state) {
    const st = state as Record<string, number>[];
    const g = ds.columns.find((c) => c.meta.id === p.groupBy || c.meta.name === p.groupBy);
    if (!g) throw new Error("Group column not found.");
    const gk = stringsOf(g);
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    cols.forEach((c, j) => {
      const vals = ds.rowIds.map((_, i) => (g.valid[i] ? st[j]![gk[i]!] : undefined));
      const name = uniqueName(`${c.meta.name}_${p.stat}_by_${g.meta.name}`, taken);
      taken.add(name);
      insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, `g${p.stat}`), name, "Float", vals.map((v) => v ?? 0), vals.map((v) => v !== undefined))]);
    });
    return { dataset: await rebuild(ds, { insertAfter }) };
  },
  schemaEffect(schema, cols, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    const gname = schema.columns.find((c) => c.id === p.groupBy || c.name === p.groupBy)?.name ?? String(p.groupBy);
    for (const c of cols) {
      const name = uniqueName(`${c.name}_${p.stat}_by_${gname}`, taken);
      taken.add(name);
      next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, `g${p.stat}`), name, type: "Float" }]);
    }
    return { schema: next };
  },
  codegen: (cols, p) =>
    cols.map((c) => {
      const agg = p.stat === "quantile" ? `quantile(${p.q ?? 0.5})` : p.stat === "mode" ? "agg(lambda s: s.mode().min())" : `${p.stat}()`;
      return `df[${py(`${c}_${p.stat}_by_${p.groupBy}`)}] = df[${py(String(p.groupBy))}].map(df[is_train].groupby(${py(String(p.groupBy))})[${py(c)}].${agg})`;
    }),
};

const pivot: OperationSpec = {
  id: "pivot_wider",
  version: 1,
  family: "structure",
  label: "Pivot to wide",
  doc: { summary: "One row per index combination, one column per value of a 'columns' column (in order of appearance), filled from a values column: a repeated cell is refused, or the rows of each cell are aggregated (count, sum, mean, median, min, max, first, last of the present values), with an optional fill value.", reference: "pandas.DataFrame.pivot(index, columns, values) / pivot_table(aggfunc, fill_value)", notes: "Mixes rows: place it before the split." },
  params: [
    { name: "index", type: "columns", default: [], basic: true },
    { name: "columnsFrom", type: "column", default: "", basic: true },
    { name: "valuesFrom", type: "column", default: "", basic: true },
    { name: "aggregation", type: "enum", default: "none", choices: ["none", "count", "sum", "mean", "median", "min", "max", "first", "last"], basic: true, doc: "none: a repeated cell is an error (pivot); otherwise the rows of each cell are aggregated (pivot_table)." },
    { name: "fillValue", type: "number", default: null, nullable: true, doc: "Replaces the missing cells of an aggregated pivot." },
  ],
  columns: null,
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, _c, p) {
    const out = await pivotWider(ds, { index: p.index as string[], columns: p.columnsFrom as string, values: p.valuesFrom as string, aggregation: (p.aggregation as PivotAggregation | undefined) ?? "none", fillValue: (p.fillValue as number | null | undefined) ?? null });
    return { dataset: await rekey(ds, out) };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["New columns depend on the data values."] }),
  codegen: (_c, p) => [
    !p.aggregation || p.aggregation === "none"
      ? `df = df.pivot(index=${pyList(p.index as string[])}, columns=${py(p.columnsFrom as string)}, values=${py(p.valuesFrom as string)}).reset_index()`
      : `df = df.pivot_table(index=${pyList(p.index as string[])}, columns=${py(p.columnsFrom as string)}, values=${py(p.valuesFrom as string)}, aggfunc=${py(p.aggregation as string)}, fill_value=${p.fillValue ?? "None"}, sort=False).reset_index()`,
  ],
};

const melt: OperationSpec = {
  id: "melt_longer",
  version: 1,
  family: "structure",
  label: "Melt to long",
  doc: { summary: "Turn the selected columns into rows: one (variable, value) pair per row and column, keeping identifier columns.", reference: "pandas.melt(id_vars, value_vars, var_name, value_name)", notes: "Mixes rows: place it before the split." },
  params: [
    { name: "idVars", type: "columns", default: [], basic: true },
    { name: "varName", type: "string", default: "variable" },
    { name: "valueName", type: "string", default: "value" },
  ],
  columns: { min: 1 },
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, cols, p) {
    const out = await meltLonger(ds, { idVars: p.idVars as string[], valueVars: cols.map((c) => c.meta.name), varName: p.varName as string, valueName: p.valueName as string });
    return { dataset: await rekey(ds, out) };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["Output: id columns + variable + value."] }),
  codegen: (cols, p) => [`df = df.melt(id_vars=${pyList(p.idVars as string[])}, value_vars=${pyList(cols)}, var_name=${py(p.varName as string)}, value_name=${py(p.valueName as string)})`],
};

const transpose: OperationSpec = {
  id: "transpose",
  version: 1,
  family: "structure",
  label: "Transpose",
  doc: { summary: "Rows become columns: each selected numeric column becomes a row; new column names come from a label column (or row numbers).", reference: "pandas.DataFrame.T", notes: "Mixes rows: place it before the split." },
  params: [{ name: "labelColumn", type: "column", default: null, nullable: true, basic: true }],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, cols, p) {
    const lab = p.labelColumn ? ds.columns.find((c) => c.meta.id === p.labelColumn || c.meta.name === p.labelColumn) : null;
    if (p.labelColumn && !lab) throw new Error("Label column not found.");
    const labels = lab ? stringsOf(lab).map((s, i) => (lab.valid[i] ? s : `row${i + 1}`)) : ds.rowIds.map((_, i) => `row${i + 1}`);
    const taken = new Set<string>(["variable"]);
    const num = cols.map(numericOf);
    const columns: ColumnData[] = [newColumn("t:variable", "variable", "Text", cols.map((c) => c.meta.name), cols.map(() => true))];
    labels.forEach((l, i) => {
      const name = uniqueName(l, taken);
      taken.add(name);
      columns.push(newColumn(`t:${i}`, name, "Float", num.map((n) => n.values[i]!), num.map((n) => n.valid[i]!)));
    });
    return {
      dataset: await createDataset({ id: ds.id, columns, rowCount: cols.length, rowIds: cols.map((c) => `col:${c.meta.id}`), parentFingerprint: ds.fingerprint, version: ds.version + 1 }),
    };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["Output columns depend on the row count / labels."] }),
  codegen: (cols, p) => [`df = df.set_index(${py(String(p.labelColumn ?? "index"))})[${pyList(cols)}].T.rename_axis("variable").reset_index()`],
};

export const reshapeOps: OperationSpec[] = [groupBy, groupStats, pivot, melt, transpose];

void floatColumn;
