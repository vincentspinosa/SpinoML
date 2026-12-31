/**
 * Window operations: lag / lead, diff, pct_change, rolling — in the current row order, optionally within
 * groups of an entity column (kernels run per group slice). Sort the rows first.
 */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import * as fe from "../../engine/feature-eng-api";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import type { DatasetSchema } from "../schema";
import { columnOf, derivedId, newColumn, numericOf, rebuild, schemaInsertAfter, uniqueName } from "./util";

type Series = { values: number[]; valid: boolean[] };

function groupSlices(ds: CanonicalDataset, groupBy: unknown): number[][] {
  const all = ds.rowIds.map((_, i) => i);
  if (!groupBy) return [all];
  const g = columnOf(ds, groupBy);
  if (!g) throw new Error(`Group column "${String(groupBy)}" not found.`);
  const m = new Map<string, number[]>();
  for (const i of all) {
    const k = g.valid[i] ? `v${String(g.values[i])}` : "\u0000";
    const l = m.get(k) ?? [];
    l.push(i);
    m.set(k, l);
  }
  return [...m.values()];
}

/** Run `f` on each group slice and scatter the results back to row order. */
function perGroup(s: Series, slices: number[][], f: (x: Series) => Series): Series {
  const values = new Array<number>(s.values.length).fill(0);
  const valid = new Array<boolean>(s.values.length).fill(false);
  for (const sl of slices) {
    const r = f({ values: sl.map((i) => s.values[i]!), valid: sl.map((i) => s.valid[i]!) });
    sl.forEach((i, k) => {
      values[i] = r.values[k]!;
      valid[i] = r.valid[k]!;
    });
  }
  return { values, valid };
}

const reverse = (s: Series): Series => ({ values: [...s.values].reverse(), valid: [...s.valid].reverse() });

const GROUP: ParamSpec = { name: "groupBy", type: "column", default: null, nullable: true, doc: "Compute inside each group of this column only." };

function windowOp(args: {
  id: string;
  label: string;
  doc: OperationSpec["doc"];
  params: ParamSpec[];
  suffix: (p: ParamValues) => string;
  compute: (ex: EngineExports, s: Series, p: ParamValues) => Series;
}): OperationSpec {
  return {
    id: args.id,
    version: 1,
    family: "window",
    label: args.label,
    doc: args.doc,
    params: [...args.params, GROUP],
    columns: { min: 1, types: NUMERIC_TYPES },
    kind: "stateless",
    async apply(ds, cols, p, _s, ctx) {
      const slices = groupSlices(ds, p.groupBy);
      const taken = new Set(ds.columns.map((c) => c.meta.name));
      const insertAfter = new Map<string, ColumnData[]>();
      for (const c of cols) {
        const r = perGroup(numericOf(c), slices, (x) => args.compute(ctx.exports, x, p));
        const sfx = args.suffix(p);
        const name = uniqueName(`${c.meta.name}_${sfx}`, taken);
        taken.add(name);
        insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, sfx), name, "Float", r.values, r.valid)]);
      }
      return { dataset: await rebuild(ds, { insertAfter }) };
    },
    schemaEffect(schema, cols, p) {
      const taken = new Set(schema.columns.map((c) => c.name));
      let next: DatasetSchema = schema;
      const sfx = args.suffix(p);
      for (const c of cols) {
        const name = uniqueName(`${c.name}_${sfx}`, taken);
        taken.add(name);
        next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, sfx), name, type: "Float" }]);
      }
      return { schema: next };
    },
  };
}

const ROLL_KINDS = ["mean", "sum", "min", "max", "std", "median", "var", "count", "quantile"] as const;

/** Linear-interpolation quantile (type 7, pandas' default) of sorted values. */
function quantileSorted(sorted: number[], q: number): number {
  const h = (sorted.length - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.ceil(h);
  return lo === hi ? sorted[lo]! : sorted[lo]! + (h - lo) * (sorted[hi]! - sorted[lo]!);
}

/** Sample variance (ddof 1) by two passes over the values (missing when fewer than 2). */
function sampleVar(xs: number[]): number | null {
  if (xs.length < 2) return null;
  let m = 0;
  for (const x of xs) m += x;
  m /= xs.length;
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return ss / (xs.length - 1);
}

/** Statistics the engine kernels do not cover, over the present values of a window. */
function statOf(xs: number[], kind: string, q: number): number | null {
  if (kind === "count") return xs.length;
  if (!xs.length) return null;
  if (kind === "prod") return xs.reduce((a, b) => a * b, 1);
  if (kind === "var") return sampleVar(xs);
  if (kind === "std") {
    const v = sampleVar(xs);
    return v === null ? null : Math.sqrt(v);
  }
  const sorted = [...xs].sort((a, b) => a - b);
  return kind === "median" ? quantileSorted(sorted, 0.5) : quantileSorted(sorted, q);
}

export const windowOps: OperationSpec[] = [
  windowOp({
    id: "lag",
    label: "Lag / lead",
    doc: { summary: "The value of the previous row (or of `periods` rows before; negative: after), in the current order, and within each group with groupBy. The first rows have no previous row: their value is missing.", reference: "pandas.Series.shift(k)" },
    params: [{ name: "periods", type: "int", default: 1, basic: true, doc: "How many rows before. A negative number: after." }],
    suffix: (p) => ((p.periods as number) >= 0 ? `lag${p.periods}` : `lead${-(p.periods as number)}`),
    compute: (ex, s, p) => {
      const k = p.periods as number;
      if (k === 0) return { values: [...s.values], valid: [...s.valid] };
      if (s.values.length === 0) return s;
      return k > 0 ? fe.lagFeature(ex, s.values, s.valid, k) : reverse(fe.lagFeature(ex, [...s.values].reverse(), [...s.valid].reverse(), -k));
    },
  }),
  windowOp({
    id: "diff",
    label: "Difference / % change",
    doc: { summary: "The difference with the previous row (or with `periods` rows before), or the relative change. The first rows of each group have no previous row: their value is missing. So is a change relative to 0.", reference: "pandas.Series.diff / pct_change(fill_method=None)" },
    params: [
      { name: "periods", type: "int", default: 1, basic: true },
      { name: "mode", type: "enum", default: "diff", choices: ["diff", "pct_change"], basic: true },
    ],
    suffix: (p) => `${p.mode === "diff" ? "diff" : "pct"}${p.periods}`,
    compute: (ex, s, p) => {
      const k = p.periods as number;
      if (k === 0) throw new Error("periods cannot be 0.");
      if (s.values.length === 0) return s;
      const m = p.mode as "diff" | "pct_change";
      const r = k > 0 ? fe.diffFeature(ex, s.values, s.valid, k, m) : reverse(fe.diffFeature(ex, [...s.values].reverse(), [...s.valid].reverse(), -k, m));
      // A change relative to 0 is not a number (±∞, or NaN for 0 / 0): missing, as in "Math operations".
      return { values: r.values, valid: r.valid.map((ok, i) => ok && Number.isFinite(r.values[i]!)) };
    },
  }),
  windowOp({
    id: "rolling",
    label: "Rolling window",
    doc: {
      summary: "A statistic of the last `window` rows, the current one included, within each group with groupBy. The first rows have fewer rows before them than the window: their value is missing, unless minPeriods accepts fewer. closed: \"left\" leaves the current row out, to predict it without using it.",
      reference: 'pandas.Series.rolling(window, min_periods, closed="right"|"left")',
    },
    params: [
      { name: "window", type: "int", default: 3, min: 1, basic: true },
      { name: "stat", type: "enum", default: "mean", choices: [...ROLL_KINDS], basic: true },
      { name: "minPeriods", type: "int", default: null, nullable: true, min: 1, doc: "The fewest values a window needs. null: as many as the window." },
      { name: "closed", type: "enum", default: "right", choices: ["right", "left"] },
      { name: "q", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "stat", values: ["quantile"] }, basic: true, doc: "The level of the quantile (0.5: the median)." },
    ],
    suffix: (p) => `roll${p.window}_${p.stat}${p.closed === "left" ? "_prev" : ""}`,
    compute: (ex, s, p) => {
      if (s.values.length === 0) return s;
      const window = p.window as number;
      const minPeriods = (p.minPeriods as number | null) ?? window;
      if (minPeriods > window) throw new Error("minPeriods cannot exceed window.");
      let r: Series;
      if (p.stat === "count" || p.stat === "quantile") {
        // Counted / interpolated here: the kernel covers the moment statistics.
        const n = s.values.length;
        r = { values: new Array<number>(n).fill(0), valid: new Array<boolean>(n).fill(false) };
        for (let t = 0; t < n; t++) {
          const win: number[] = [];
          for (let j = Math.max(0, t - window + 1); j <= t; j++) if (s.valid[j]) win.push(s.values[j]!);
          // pandas: count needs min_periods rows in the window (present or not); the others min_periods present values.
          if ((p.stat === "count" ? Math.min(t + 1, window) : win.length) < minPeriods) continue;
          r.values[t] = statOf(win, p.stat as string, (p.q as number | undefined) ?? 0.5)!;
          r.valid[t] = true;
        }
      } else r = fe.rollingFeature(ex, s.values, s.valid, { window, minPeriods, skipMissing: true, kind: p.stat as fe.RollKind });
      return p.closed === "left" ? fe.lagFeature(ex, r.values, r.valid, 1) : r;
    },
  }),
];
