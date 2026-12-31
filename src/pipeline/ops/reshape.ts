/** Reshaping and aggregation, plus fitted group statistics. */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { groupByAggregate, type AggOp } from "../../preprocessing/ops/groupby";
import { apiMax, apiMean, apiMedian, apiMin, apiSampleStd, apiSampleVar, apiSum } from "../../preprocessing/ops/agg-wasm";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES, type ColumnSchema } from "../schema";
import { columnOf, derivedId, floatColumn, newColumn, numericOf, rebuild, schemaInsertAfter, stringsOf, uniqueName } from "./util";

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
    summary: "One row per combination of the key columns (in their order of appearance), with aggregates of the selected columns: count, sum, mean, median, min, max, std, var, first, last, nunique, quantile, mode. Rows with a missing key are dropped (reported).",
    reference: "pandas.DataFrame.groupby(keys, sort=False).agg(...)",
    notes: "Mixes rows: place it before the split.",
  },
  params: [
    { name: "keys", type: "columns", default: [], basic: true, doc: "The columns that make the groups." },
    { name: "aggregations", type: "list", items: "string", default: ["mean"], basic: true, doc: "What is computed for each selected column." },
    { name: "q", type: "number", default: 0.5, min: 0, max: 1, doc: "The level of the quantile (0.5: the median)." },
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
    return { dataset: await rekey(ds, r.dataset), warnings: r.droppedMissingKeyRows ? [`${r.droppedMissingKeyRows} row(s) without a value in ${(p.keys as string[]).map((k) => `"${k}"`).join(" or ")} are in no group.`] : [], diagnostics: { groups: r.dataset.rowIds.length, droppedMissingKeyRows: r.droppedMissingKeyRows } };
  },
  schemaEffect(schema, cols, p) {
    const keys = (p.keys as string[]).flatMap((k) => schema.columns.filter((c) => c.id === k || (c.name === k && !schema.columns.some((x) => x.id === k))));
    const type = (op: string, t: ColumnSchema["type"]): ColumnSchema["type"] => (op === "count" || op === "nunique" ? "Integer" : ["first", "last", "min", "max", "mode"].includes(op) ? t : "Float");
    const columns: ColumnSchema[] = keys.map((c) => ({ ...c, id: `gk_${c.id}` }));
    for (const c of cols) for (const op of p.aggregations as string[]) columns.push({ id: `ga_${columns.length}`, name: `${c.name}_${op}`, type: type(op, c.type) });
    return { schema: { columns, ...(schema.open ? { open: true } : {}) }, roles: {} };
  },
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
    summary: "Add to every row a statistic of its group: with groupBy \"size\" and stat \"mean\", each row gets the average price of its size, not of the row itself. It is computed on the training rows only. A group never seen in training gives a missing value.",
    reference: "df.groupby(g)[c].transform(stat) learned on training rows",
  },
  params: [
    { name: "groupBy", type: "column", default: null, nullable: true, basic: true },
    { name: "stat", type: "enum", default: "mean", choices: [...STATS], basic: true },
    { name: "q", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "stat", values: ["quantile"] }, basic: true, doc: "The level of the quantile (0.5: the median)." },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const g = columnOf(ds, p.groupBy);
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
    const g = columnOf(ds, p.groupBy);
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
};

export const reshapeOps: OperationSpec[] = [groupBy, groupStats];

void floatColumn;
