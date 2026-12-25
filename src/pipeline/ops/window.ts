/**
 * Window operations (Audit 01 WIN-*): lag / lead, diff, pct_change, rolling,
 * cumulative — in the current row order, optionally within groups of an
 * entity column (kernels run per group slice). Sort the rows first.
 */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import * as fe from "../../engine/feature-eng-api";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import type { DatasetSchema } from "../schema";
import { derivedId, newColumn, numericOf, py, rebuild, schemaInsertAfter, uniqueName } from "./util";

type Series = { values: number[]; valid: boolean[] };

function groupSlices(ds: CanonicalDataset, groupBy: unknown): number[][] {
  const all = ds.rowIds.map((_, i) => i);
  if (!groupBy) return [all];
  const g = ds.columns.find((c) => c.meta.id === groupBy || c.meta.name === groupBy);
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

const GROUP: ParamSpec = { name: "groupBy", type: "column", default: null, nullable: true, doc: "Compute within each group (entity) of this column." };

function windowOp(args: {
  id: string;
  label: string;
  doc: OperationSpec["doc"];
  params: ParamSpec[];
  suffix: (p: ParamValues) => string;
  compute: (ex: EngineExports, s: Series, p: ParamValues) => Series;
  pandas: (col: string, p: ParamValues) => string;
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
    codegen: (cols, p) =>
      cols.map((c) => {
        const expr = p.groupBy
          ? `df.groupby(${py(String(p.groupBy))})[${py(c)}].transform(lambda s: ${args.pandas("s", p)})`
          : args.pandas(`df[${py(c)}]`, p);
        return `df[${py(`${c}_${args.suffix(p)}`)}] = ${expr}`;
      }),
  };
}

const ROLL_KINDS = ["mean", "sum", "min", "max", "std", "median", "var", "count", "quantile"] as const;
const CUM_KINDS = ["sum", "mean", "min", "max", "prod", "count", "std", "var", "median"] as const;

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

/**
 * Exponentially weighted mean, exactly as pandas computes it (pandas/_libs/window/aggregations.pyx
 * `ewm`, com form): adjust, ignore_na and min_periods; missing rows keep the running value.
 */
export function ewmMean(s: Series, alpha: number, adjust: boolean, ignoreNa: boolean, minPeriods: number): Series {
  const n = s.values.length;
  const values = new Array<number>(n).fill(0);
  const valid = new Array<boolean>(n).fill(false);
  if (!n) return { values, valid };
  const minp = Math.max(minPeriods, 1);
  const oldWtFactor = 1 - alpha;
  const newWt = adjust ? 1 : alpha;
  let weighted = s.valid[0] ? s.values[0]! : NaN;
  let nobs = s.valid[0] ? 1 : 0;
  let oldWt = 1;
  if (nobs >= minp) {
    values[0] = weighted;
    valid[0] = true;
  }
  for (let i = 1; i < n; i++) {
    const obs = s.valid[i]!;
    const cur = obs ? s.values[i]! : NaN;
    nobs += obs ? 1 : 0;
    if (!Number.isNaN(weighted)) {
      if (obs || !ignoreNa) {
        oldWt *= oldWtFactor;
        if (obs) {
          if (weighted !== cur) weighted = (oldWt * weighted + newWt * cur) / (oldWt + newWt);
          oldWt = adjust ? oldWt + newWt : 1;
        }
      }
    } else if (obs) weighted = cur;
    if (nobs >= minp && !Number.isNaN(weighted)) {
      values[i] = weighted;
      valid[i] = true;
    }
  }
  return { values, valid };
}

/** alpha of pandas' ewm from span, com, half-life or alpha. */
export function ewmAlpha(form: string, v: number): number {
  switch (form) {
    case "span":
      if (!(v >= 1)) throw new Error("span must be at least 1.");
      return 2 / (v + 1);
    case "com":
      if (!(v >= 0)) throw new Error("com must be at least 0.");
      return 1 / (1 + v);
    case "halflife":
      if (!(v > 0)) throw new Error("halflife must be positive.");
      return 1 - Math.exp(Math.log(0.5) / v);
    default:
      if (!(v > 0 && v <= 1)) throw new Error("alpha must be in (0, 1].");
      return v;
  }
}

export const windowOps: OperationSpec[] = [
  windowOp({
    id: "lag",
    label: "Lag / lead",
    doc: { summary: "Value k rows earlier (lag, k > 0) or later (lead, k < 0), in the current order.", reference: "pandas.Series.shift(k)" },
    params: [{ name: "periods", type: "int", default: 1, basic: true, doc: "k > 0: previous rows; k < 0: following rows." }],
    suffix: (p) => ((p.periods as number) >= 0 ? `lag${p.periods}` : `lead${-(p.periods as number)}`),
    compute: (ex, s, p) => {
      const k = p.periods as number;
      if (k === 0) return { values: [...s.values], valid: [...s.valid] };
      if (s.values.length === 0) return s;
      return k > 0 ? fe.lagFeature(ex, s.values, s.valid, k) : reverse(fe.lagFeature(ex, [...s.values].reverse(), [...s.valid].reverse(), -k));
    },
    pandas: (src, p) => `${src}.shift(${p.periods})`,
  }),
  windowOp({
    id: "diff",
    label: "Difference / % change",
    doc: { summary: "x_t − x_{t−k}, or the relative change x_t / x_{t−k} − 1 (k < 0 compares with following rows; a change relative to 0 is missing).", reference: "pandas.Series.diff / pct_change(fill_method=None)" },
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
    pandas: (src, p) => (p.mode === "diff" ? `${src}.diff(${p.periods})` : `${src}.pct_change(${p.periods}, fill_method=None).replace([np.inf, -np.inf], np.nan)`),
  }),
  windowOp({
    id: "rolling",
    label: "Rolling window",
    doc: {
      summary: "Statistic over the last `window` rows (mean, sum, min, max, std, median, var — sample statistics). closed = left excludes the current row (no look-ahead into the value being predicted).",
      reference: 'pandas.Series.rolling(window, min_periods, closed="right"|"left")',
    },
    params: [
      { name: "window", type: "int", default: 3, min: 1, basic: true },
      { name: "stat", type: "enum", default: "mean", choices: [...ROLL_KINDS], basic: true },
      { name: "minPeriods", type: "int", default: null, nullable: true, min: 1, doc: "Empty = window." },
      { name: "closed", type: "enum", default: "right", choices: ["right", "left"] },
      { name: "q", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "stat", values: ["quantile"] }, basic: true, doc: "Level of the quantile (linear interpolation)." },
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
    pandas: (src, p) =>
      `${src}.rolling(${p.window}, min_periods=${(p.minPeriods as number | null) ?? p.window}, closed=${py(p.closed === "left" ? "left" : "right")}).${p.stat === "quantile" ? `quantile(${p.q ?? 0.5})` : `${p.stat}()`}`,
  }),
  windowOp({
    id: "cumulative",
    label: "Cumulative statistic",
    doc: {
      summary: "Running statistic from the first row: sum, mean, min, max, product, count, standard deviation, variance or median of the values so far (sample statistics). A missing value stays missing; later rows go on from the present values.",
      reference: "pandas.Series.cumsum / cumprod / cummin / cummax / expanding().mean() / count() / std() / var() / median()",
    },
    params: [{ name: "stat", type: "enum", default: "sum", choices: [...CUM_KINDS], basic: true }],
    suffix: (p) => `cum${p.stat}`,
    compute: (ex, s, p) => {
      if (!s.values.length) return s;
      if (["sum", "mean", "min", "max"].includes(p.stat as string)) return fe.cumulativeFeature(ex, s.values, s.valid, { kind: p.stat as fe.CumKind, skipMissing: true });
      const n = s.values.length;
      const out: Series = { values: new Array<number>(n).fill(0), valid: new Array<boolean>(n).fill(false) };
      const seen: number[] = [];
      let prod = 1;
      for (let i = 0; i < n; i++) {
        if (!s.valid[i]) continue;
        seen.push(s.values[i]!);
        prod *= s.values[i]!;
        const v = p.stat === "prod" ? prod : statOf(seen, p.stat as string, 0.5);
        if (v === null || Number.isNaN(v)) continue;
        out.values[i] = v;
        out.valid[i] = true;
      }
      return out;
    },
    pandas: (src, p) => (["sum", "min", "max", "prod"].includes(p.stat as string) ? `${src}.cum${p.stat}()` : `${src}.expanding().${p.stat}().where(${src}.notna())`),
  }),
  windowOp({
    id: "ewm_mean",
    label: "Exponentially weighted mean",
    doc: {
      summary: "Running mean that weights recent rows more: weights (1 − α)^k, with α from a span, a centre of mass, a half-life or α itself. adjust divides by the sum of the weights (pandas' default); ignore_na decides whether missing rows count in the decay.",
      formula: "α = 2 / (span + 1) = 1 / (1 + com) = 1 − exp(ln 0.5 / halflife)",
      reference: "pandas.Series.ewm(span | com | halflife | alpha, adjust, ignore_na, min_periods).mean()",
    },
    params: [
      { name: "form", type: "enum", default: "span", choices: ["span", "com", "halflife", "alpha"], basic: true },
      { name: "value", type: "number", default: 3, min: 0, basic: true, doc: "The span, centre of mass, half-life (rows) or α." },
      { name: "adjust", type: "bool", default: true },
      { name: "ignoreNa", type: "bool", default: false },
      { name: "minPeriods", type: "int", default: 0, min: 0 },
    ],
    suffix: (p) => `ewm_${p.form}${p.value}`,
    compute: (_ex, s, p) => ewmMean(s, ewmAlpha(p.form as string, p.value as number), p.adjust !== false, !!p.ignoreNa, (p.minPeriods as number) ?? 0),
    pandas: (src, p) => `${src}.ewm(${p.form}=${p.value}, adjust=${p.adjust !== false ? "True" : "False"}, ignore_na=${p.ignoreNa ? "True" : "False"}, min_periods=${p.minPeriods ?? 0}).mean()`,
  }),
  rowNumberInGroup(),
];

/** groupby().cumcount(): the row's position within its group (0-based, or 1-based), in the current order. */
function rowNumberInGroup(): OperationSpec {
  return {
    id: "row_number_in_group",
    version: 1,
    family: "window",
    label: "Row number within group",
    doc: { summary: "Position of each row within its group (or the whole table), in the current row order: 0, 1, 2… (or from 1). A missing group value is a group of its own.", reference: "pandas.DataFrame.groupby(g, dropna=False).cumcount()" },
    params: [
      { name: "name", type: "string", default: "row_in_group", basic: true },
      { name: "start", type: "int", default: 0, min: 0, max: 1 },
      { ...GROUP, basic: true },
    ],
    columns: null,
    kind: "stateless",
    async apply(ds, _c, p) {
      const slices = groupSlices(ds, p.groupBy);
      const out = new Array<bigint>(ds.rowIds.length).fill(0n);
      for (const sl of slices) sl.forEach((i, k) => (out[i] = BigInt(k + ((p.start as number) ?? 0))));
      const name = uniqueName(p.name as string, ds.columns.map((c) => c.meta.name));
      return { dataset: await rebuild(ds, { insertAfter: new Map([["", [newColumn("row_in_group", name, "Integer", out, out.map(() => true))]]]) }) };
    },
    schemaEffect: (schema, _c, p) => ({ schema: { ...schema, columns: [...schema.columns, { id: "row_in_group", name: uniqueName(p.name as string, schema.columns.map((c) => c.name)), type: "Integer", missingPct: 0 }] } }),
    codegen: (_c, p) => [p.groupBy ? `df[${py(p.name as string)}] = df.groupby(${py(String(p.groupBy))}, dropna=False).cumcount() + ${p.start ?? 0}` : `df[${py(p.name as string)}] = np.arange(len(df)) + ${p.start ?? 0}`],
  };
}

