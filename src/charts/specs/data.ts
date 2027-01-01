/**
 * Data charts: line / run sequence, grouped box plots, scatter with colour / size and
 * OLS / LOWESS trend, grouped / stacked bars. Statistics come from Wasm; layout geometry
 * (jitter offsets, pixel sizes) is computed here.
 */
import type { EChartsOption } from "echarts";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { cellText } from "../../dataset/datetime-text";
import type { EngineExports } from "../../engine/types";
import { boxStats, lowess, olsLine, argsortWasm } from "../../engine/chart-stats-api";
import { contingency } from "../../engine/metrics-ext-api";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { chartPalette } from "../../styles/palette";
import { registerChart, type ChartSpec } from "../registry";
import { dots, LARGE_DATA } from "../policy";

// ── helpers ──────────────────────────────────────────────────────────────
function col(ds: CanonicalDataset, ref: string): ColumnData {
  const c = ds.columns.find((x) => x.meta.name === ref) ?? ds.columns.find((x) => x.meta.id === ref);
  if (!c) throw new Error(`Column "${ref}" not found.`);
  return c;
}
function num(c: ColumnData, i: number): number | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  const x = typeof v === "number" ? v : typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : NaN;
  return Number.isFinite(x) ? x : null;
}
/** A number, or a date as milliseconds since 1970 (UTC). */
function position(c: ColumnData, i: number): number | null {
  if (c.meta.storedType !== "Date" && c.meta.storedType !== "Datetime") return num(c, i);
  if (!c.valid[i]) return null;
  const v = c.values[i];
  const ms = typeof v === "object" && v !== null ? (v as { epochMs: number }).epochMs : Date.parse(`${String(v)}T00:00:00Z`);
  return Number.isFinite(ms) ? ms : null;
}
const key = (c: ColumnData, i: number): string | null => (c.valid[i] ? cellText(c.values[i]!) : null);
/** Sorted distinct labels (numeric order when all numeric). */
function labelsOf(keys: Array<string | null>): string[] {
  const u = [...new Set(keys.filter((k): k is string => k !== null))];
  const allNum = u.every((k) => Number.isFinite(Number(k)));
  return u.sort((a, b) => (allNum ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
}
/** All rows when n ≤ max, else a seeded sample (sample stream), in row order. */
function sampleRows(ex: EngineExports, rows: number[], max: number, seed: bigint): { rows: number[]; sampled: boolean } {
  if (rows.length <= max) return { rows, sampled: false };
  const pick = fisherYatesIndices(ex, rows.length, seed, "sample").slice(0, max).sort((a, b) => a - b);
  return { rows: pick.map((i) => rows[i]!), sampled: true };
}
const pal = () => chartPalette();
function base(title: string): EChartsOption {
  const c = pal();
  return { title: { text: title, left: "center", textStyle: { color: c.black, fontSize: 14, fontWeight: 600 } }, backgroundColor: c.white, textStyle: { color: c.black }, color: c.series, grid: { left: 56, right: 24, top: 48, bottom: 48 }, tooltip: { trigger: "item" }, animation: false };
}
const vAxis = (name?: string, extra: Record<string, unknown> = {}) => ({ type: "value" as const, scale: true, ...(name ? { name } : {}), ...extra });
const MAX_POINTS = LARGE_DATA.POINT_SAMPLE;
/** What a chart says when it can't draw every group of a column: in its title, and in its warnings. */
const firstOf = (drawn: number, all: number): string => (drawn < all ? ` (the first ${drawn} of ${all})` : "");
const leftOut = (column: string, what: string, drawn: number, all: number, rest = ""): string[] =>
  drawn < all ? [`“${column}” has ${all} ${what}: the chart shows the first ${drawn}, in order${rest}. To choose them, keep their rows with filterRows, or put the rare ones together with rareGroup.`] : [];

// ── line / run sequence ──────────────────────────────────────────────────
interface LineData {
  xName: string;
  x: number[];
  series: Array<{ name: string; y: Array<number | null> }>;
  rowIndices: number[];
  /** true: `x` holds dates, as milliseconds since 1970 (UTC). */
  dates?: boolean;
}
const line: ChartSpec<LineData> = {
  kind: "line",
  label: "Line / run-sequence plot",
  purpose: "data",
  doc: "Values in row order (run sequence) or ordered by an x column; gaps where values are missing.",
  inputs: { columns: { min: 1, max: 6, numeric: true }, needs: ["dataset"] },
  options: [{ name: "xColumn", type: "string", default: "", doc: "The column of the horizontal axis: numbers or dates. An empty text: the order of the rows." }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cols = r.columns.map((x) => col(ds, x));
    let rows = ds.rowIds.map((_, i) => i);
    let x: number[];
    let xName = "row";
    const xc = (r.options.xColumn as string) ? col(ds, r.options.xColumn as string) : null;
    const dates = xc?.meta.storedType === "Date" || xc?.meta.storedType === "Datetime";
    if (xc) {
      if (xc.meta.storedType === "Text" || xc.meta.storedType === "Categorical") throw new Error(`the horizontal axis (xColumn) is a column of numbers or dates, and "${xc.meta.name}" is ${xc.meta.storedType}.`);
      rows = rows.filter((i) => position(xc, i) !== null);
      const o = argsortWasm(ctx.exports, rows.map((i) => position(xc, i)!));
      rows = o.map((k) => rows[k]!);
      x = rows.map((i) => position(xc, i)!);
      xName = xc.meta.name;
    } else x = rows.map((i) => i + 1);
    return { xName, x, series: cols.map((c) => ({ name: c.meta.name, y: rows.map((i) => num(c, i)) })), rowIndices: rows, ...(dates ? { dates: true } : {}) };
  },
  toEcharts: (d) => ({
    ...(d.dates ? { useUTC: true } : {}),
    ...base(d.xName === "row" ? "Run-sequence plot" : `Line plot over ${d.xName}`),
    ...(d.series.length > 1 ? { legend: { bottom: 0 } } : {}),
    tooltip: { trigger: "axis" },
    xAxis: d.dates ? { type: "time" as const, name: d.xName, axisLabel: { hideOverlap: true } } : vAxis(d.xName),
    yAxis: vAxis(d.series.length === 1 ? d.series[0]!.name : undefined),
    series: d.series.map((s) => ({ name: s.name, type: "line", showSymbol: d.x.length <= 200, connectNulls: false, data: d.x.map((xv, i) => [xv, s.y[i]]) })),
  }),
};

// ── grouped box plot ─────────────────────────────────────────────────────
interface BoxData {
  column: string;
  /** The column of the groups, if any. */
  by: string | null;
  groups: string[];
  /** How many groups the column has: the first 50 are drawn. */
  groupCount: number;
  boxes: Array<{ q1: number; q2: number; q3: number; low: number; high: number; outliers: number[]; n: number }>;
}
const boxGrouped: ChartSpec<BoxData> = {
  kind: "box_grouped",
  label: "Box plots by group",
  purpose: "data",
  doc: "One box per group: quartiles (type 7), whiskers at 1.5 IQR, outliers as points.",
  inputs: { columns: { min: 1, max: 1, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const c = col(ds, r.columns[0]!);
    const g = r.groupBy ? col(ds, r.groupBy) : null;
    const keys = ds.rowIds.map((_, i) => (g ? key(g, i) : c.meta.name));
    const labels = labelsOf(keys);
    const groups = labels.slice(0, 50);
    const boxes = groups.map((lab) => {
      const v = ds.rowIds.map((_, i) => i).filter((i) => keys[i] === lab && num(c, i) !== null).map((i) => num(c, i)!);
      if (!v.length) return { q1: NaN, q2: NaN, q3: NaN, low: NaN, high: NaN, outliers: [], n: 0 };
      return { ...boxStats(ctx.exports, v), n: v.length };
    });
    return { column: c.meta.name, by: g?.meta.name ?? null, groups, groupCount: labels.length, boxes };
  },
  toEcharts: (d) => ({
    ...base(d.by === null ? `Box plot: ${d.column}` : `Box plots: ${d.column} by ${d.by}${firstOf(d.groups.length, d.groupCount)}`),
    xAxis: { type: "category", data: d.groups.map((g, i) => `${g} (n=${d.boxes[i]!.n})`) },
    yAxis: vAxis(d.column),
    series: [
      { type: "boxplot", data: d.boxes.map((b) => [b.low, b.q1, b.q2, b.q3, b.high]) },
      { type: "scatter", symbolSize: 5, data: d.boxes.flatMap((b, i) => b.outliers.map((o) => [i, o])) },
    ],
  }),
  warnings: (d) => leftOut(d.by ?? "", "groups", d.groups.length, d.groupCount),
};

// ── scatter with colour / size and trend ─────────────────────────────────
interface ScatterPlus {
  xName: string;
  yName: string;
  x: number[];
  y: number[];
  rowIndices: number[];
  color: { name: string; labels: string[]; codes: number[] } | { name: string; values: number[] } | null;
  size: { name: string; values: number[] } | null;
  trend: { kind: "ols" | "lowess"; x: number[]; y: number[]; slope?: number; intercept?: number } | null;
  sampled: boolean;
}
const scatterPlus: ChartSpec<ScatterPlus> = {
  kind: "scatter_trend",
  label: "Scatter with colour, size and trend",
  purpose: "data",
  doc: "x–y scatter, points coloured by a category or a number and sized by a number, with an OLS line or a LOWESS curve (statsmodels).",
  inputs: { columns: { min: 2, max: 2, numeric: true }, needs: ["dataset"] },
  options: [
    { name: "colorBy", type: "string", default: "" },
    { name: "sizeBy", type: "string", default: "" },
    { name: "trend", type: "enum", default: "none", choices: ["none", "ols", "lowess"] },
    { name: "lowessFrac", type: "number", default: 2 / 3, min: 0, max: 1, exclusiveMin: true },
    { name: "seed", type: "seed", default: "0" },
  ],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const xc = col(ds, r.columns[0]!);
    const yc = col(ds, r.columns[1]!);
    const cc = (r.options.colorBy as string) ? col(ds, r.options.colorBy as string) : null;
    const sc = (r.options.sizeBy as string) ? col(ds, r.options.sizeBy as string) : null;
    const ok = ds.rowIds.map((_, i) => i).filter((i) => num(xc, i) !== null && num(yc, i) !== null && (!cc || cc.valid[i]) && (!sc || num(sc, i) !== null));
    const { rows, sampled } = sampleRows(ctx.exports, ok, MAX_POINTS, BigInt(String(r.options.seed)));
    const x = rows.map((i) => num(xc, i)!);
    const y = rows.map((i) => num(yc, i)!);
    let color: ScatterPlus["color"] = null;
    if (cc) {
      const numeric = ["Integer", "Float"].includes(cc.meta.storedType);
      if (numeric) color = { name: cc.meta.name, values: rows.map((i) => num(cc, i)!) };
      else {
        const labels = labelsOf(rows.map((i) => key(cc, i)));
        const m = new Map(labels.map((l, k) => [l, k]));
        color = { name: cc.meta.name, labels, codes: rows.map((i) => m.get(key(cc, i)!)!) };
      }
    }
    const size = sc ? { name: sc.meta.name, values: rows.map((i) => num(sc, i)!) } : null;
    let trend: ScatterPlus["trend"] = null;
    if (r.options.trend === "ols" && x.length >= 2) {
      const l = olsLine(ctx.exports, x, y);
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of x) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
      trend = { kind: "ols", x: [lo, hi], y: [l.intercept + l.slope * lo, l.intercept + l.slope * hi], slope: l.slope, intercept: l.intercept };
    } else if (r.options.trend === "lowess" && x.length >= 3) {
      const l = lowess(ctx.exports, x, y, r.options.lowessFrac as number);
      trend = { kind: "lowess", x: l.x, y: l.fit };
    }
    return { xName: xc.meta.name, yName: yc.meta.name, x, y, rowIndices: rows, color, size, trend, sampled };
  },
  toEcharts: (d) => {
    const c = pal();
    let smin = Infinity;
    let smax = -Infinity;
    for (const v of d.size?.values ?? []) {
      smin = Math.min(smin, v);
      smax = Math.max(smax, v);
    }
    const dot = dots(d.x.length, 7);
    const sz = (i: number) => (d.size ? 4 + (16 * (d.size.values[i]! - smin)) / (smax - smin || 1) : dot.size);
    const point = (i: number) => [d.x[i]!, d.y[i]!, d.color && "values" in d.color ? d.color.values[i]! : 0];
    const idx = d.x.map((_, i) => i);
    const series: Array<Record<string, unknown>> = [];
    if (d.color && "labels" in d.color) {
      const cl = d.color;
      cl.labels.forEach((lab, k) => series.push({ name: lab, type: "scatter", data: idx.filter((i) => cl.codes[i] === k).map((i) => ({ value: point(i), symbolSize: sz(i) })), symbolSize: dot.size, itemStyle: { opacity: dot.opacity } }));
    } else series.push({ type: "scatter", data: idx.map((i) => ({ value: point(i), symbolSize: sz(i) })), symbolSize: dot.size, itemStyle: { opacity: dot.opacity } });
    if (d.trend) series.push({ name: d.trend.kind === "ols" ? `OLS: y = ${d.trend.intercept!.toPrecision(4)} + ${d.trend.slope!.toPrecision(4)}·x` : "LOWESS", type: "line", showSymbol: false, data: d.trend.x.map((v, i) => [v, d.trend!.y[i]!]), lineStyle: { color: c.red, width: 2 } });
    return {
      ...base(`${d.yName} vs ${d.xName}${d.sampled ? ` (sample of ${MAX_POINTS})` : ""}`),
      ...(series.length > 1 ? { legend: { bottom: 0 } } : {}),
      xAxis: vAxis(d.xName),
      yAxis: vAxis(d.yName),
      ...(d.color && "values" in d.color ? { visualMap: { dimension: 2, min: d.color.values.reduce((m, v) => Math.min(m, v), Infinity), max: d.color.values.reduce((m, v) => Math.max(m, v), -Infinity), seriesIndex: 0, text: [d.color.name, ""], inRange: { color: [c.white, c.blue] } } } : {}),
      series,
    } as EChartsOption;
  },
};

// ── grouped / stacked bars ───────────────────────────────────────────────
interface CrossData {
  rowName: string;
  colName: string;
  rows: string[];
  cols: string[];
  /** rows × cols counts */
  counts: number[][];
  /** For each bar, its rows whose second category isn't one of `cols`. */
  otherCounts: number[];
  /** How many categories each column has: the first 60 (bars) and the first 30 (colours) are drawn. */
  rowCategories: number;
  colCategories: number;
}
function crossCompute(ctx: { exports: EngineExports; dataset?: CanonicalDataset }, a: string, b: string | null): CrossData {
  const ds = ctx.dataset!;
  if (!b) throw new Error("Choose a second categorical column (group by).");
  const ca = col(ds, a);
  const cb = col(ds, b);
  const ka = ds.rowIds.map((_, i) => key(ca, i));
  const kb = ds.rowIds.map((_, i) => key(cb, i));
  const ok = ds.rowIds.map((_, i) => i).filter((i) => ka[i] !== null && kb[i] !== null);
  const [allRows, allCols] = [labelsOf(ok.map((i) => ka[i]!)), labelsOf(ok.map((i) => kb[i]!))];
  const [rows, cols] = [allRows.slice(0, 60), allCols.slice(0, 30)];
  const mr = new Map(rows.map((x, k) => [x, k]));
  const mc = new Map(cols.map((x, k) => [x, k]));
  const keep = ok.filter((i) => mr.has(ka[i]!) && mc.has(kb[i]!));
  const flat = keep.length ? contingency(ctx.exports, keep.map((i) => mr.get(ka[i]!)!), keep.map((i) => mc.get(kb[i]!)!), rows.length, cols.length) : new Array<number>(rows.length * cols.length).fill(0);
  const otherCounts = new Array<number>(rows.length).fill(0);
  for (const i of ok) if (mr.has(ka[i]!) && !mc.has(kb[i]!)) otherCounts[mr.get(ka[i]!)!]!++;
  return { rowName: ca.meta.name, colName: cb.meta.name, rows, cols, counts: rows.map((_, r) => flat.slice(r * cols.length, (r + 1) * cols.length)), otherCounts, rowCategories: allRows.length, colCategories: allCols.length };
}
const groupedBars: ChartSpec<CrossData> = {
  kind: "grouped_bars",
  label: "Grouped / stacked bars",
  purpose: "data",
  doc: "Counts of one category split by another: side by side, stacked, or stacked as percentages of each bar.",
  inputs: { columns: { min: 1, max: 1, numeric: false }, groupBy: true, needs: ["dataset"] },
  options: [{ name: "mode", type: "enum", default: "grouped", choices: ["grouped", "stacked", "percent"] }],
  compute: (ctx, r) => crossCompute(ctx, r.columns[0]!, r.groupBy),
  toEcharts: (d, o) => {
    const mode = o.mode as string;
    const others = d.otherCounts.some((v) => v > 0);
    const counts = others ? d.counts.map((row, i) => [...row, d.otherCounts[i]!]) : d.counts;
    const totals = counts.map((row) => row.reduce((s, v) => s + v, 0));
    return {
      ...base(`${d.rowName} by ${d.colName}${mode === "percent" ? " (% of each bar)" : ""}${firstOf(d.rows.length, d.rowCategories)}`),
      legend: { bottom: 0 },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: d.rows },
      yAxis: { type: "value", name: mode === "percent" ? "%" : "count", ...(mode === "percent" ? { max: 100 } : { minInterval: 1 }) },
      series: [...d.cols, ...(others ? ["Other"] : [])].map((c, j) => ({ name: c, type: "bar", ...(mode !== "grouped" ? { stack: "all" } : {}), ...(j === d.cols.length ? { itemStyle: { color: pal().black, opacity: 0.25 } } : {}), data: counts.map((row, i) => (mode === "percent" ? (totals[i] ? (100 * row[j]!) / totals[i]! : 0) : row[j]!)) })),
    } as EChartsOption;
  },
  warnings: (d) => [...leftOut(d.rowName, "categories", d.rows.length, d.rowCategories), ...leftOut(d.colName, "categories", d.cols.length, d.colCategories, ", and puts the others together in “Other”")],
};

for (const s of [line, boxGrouped, scatterPlus, groupedBars] as ChartSpec<unknown>[]) registerChart(s);
