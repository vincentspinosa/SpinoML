/**
 * Data charts (engines plan 8.3): KDE, strip / swarm, line / run sequence, grouped box plots,
 * mean ± CI, scatter with colour / size and OLS / LOWESS trend, 2-D histogram and density,
 * grouped / stacked bars and the contingency heatmap, parallel coordinates, the pair plot with
 * densities on the diagonal and a hue, and the missing-value matrix. Statistics come from Wasm;
 * layout geometry (jitter offsets, swarm packing, pixel sizes) is computed here.
 */
import type { EChartsOption } from "echarts";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { gaussianKde, kdeBandwidth } from "../../engine/density-api";
import { boxStats, hist2d, kde2d, linspace, lowess, meanCi, olsLine, argsortWasm } from "../../engine/chart-stats-api";
import { contingency } from "../../engine/metrics-ext-api";
import { seedPrng, selectStream } from "../../engine/api";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { chartPalette } from "../../styles/palette";
import { computeViolin } from "../compute";
import type { ViolinChart } from "../types";
import { registerChart, type ChartSpec } from "../registry";
import { LARGE_DATA } from "../policy";

// ── helpers ──────────────────────────────────────────────────────────────
function col(ds: CanonicalDataset, ref: string): ColumnData {
  const c = ds.columns.find((x) => x.meta.id === ref || x.meta.name === ref);
  if (!c) throw new Error(`Column "${ref}" not found.`);
  return c;
}
function num(c: ColumnData, i: number): number | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  const x = typeof v === "number" ? v : typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : NaN;
  return Number.isFinite(x) ? x : null;
}
function key(c: ColumnData, i: number): string | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  return typeof v === "object" && v !== null ? String((v as { epochMs: number }).epochMs) : String(v);
}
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
type Api = { value: (d: number) => number; coord: (v: number[]) => number[]; size: (v: number[]) => number[]; visual: (k: string) => unknown };
const MAX_POINTS = LARGE_DATA.POINT_SAMPLE;

// ── KDE ──────────────────────────────────────────────────────────────────
const kde: ChartSpec<ViolinChart> = {
  kind: "kde",
  label: "Density (KDE)",
  purpose: "data",
  doc: "Gaussian kernel density estimate, one curve per group (Scott or Silverman bandwidth).",
  inputs: { columns: { min: 1, max: 1, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [
    { name: "bandwidthRule", type: "enum", default: "scott", choices: ["scott", "silverman"] },
    { name: "gridSize", type: "int", default: 128, min: 16, max: 1024 },
  ],
  compute: (ctx, r) => computeViolin(ctx.exports, ctx.dataset!, r.columns[0]!, { groupBy: r.groupBy, bandwidthRule: r.options.bandwidthRule as "scott", gridSize: r.options.gridSize as number, bandwidthMode: "per_group" }),
  toEcharts: (d) => ({
    ...base(`Density: ${d.columnNames[0]} (${d.bandwidthRule} bandwidth)`),
    ...(d.groupLabels.length > 1 ? { legend: { bottom: 0 } } : {}),
    xAxis: vAxis(d.columnNames[0]),
    yAxis: { type: "value", name: "density" },
    series: d.groupLabels.map((g, gi) => ({ name: g, type: "line", showSymbol: false, data: d.grid.map((x, i) => [x, d.densities[gi]![i]!]), areaStyle: { opacity: 0.12 } })),
  }),
};

// ── strip / swarm ────────────────────────────────────────────────────────
interface StripData {
  column: string;
  groups: string[];
  /** [group position + offset, value, row index] */
  points: Array<[number, number, number]>;
  layout: "jitter" | "swarm";
  sampled: boolean;
}
const strip: ChartSpec<StripData> = {
  kind: "strip",
  label: "Strip / swarm plot",
  purpose: "data",
  doc: "Every value as a point per group: random horizontal jitter (seeded) or a swarm layout that avoids overlaps.",
  inputs: { columns: { min: 1, max: 1, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [
    { name: "layout", type: "enum", default: "jitter", choices: ["jitter", "swarm"] },
    { name: "width", type: "number", default: 0.35, min: 0, max: 0.5 },
    { name: "seed", type: "seed", default: "0" },
  ],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const c = col(ds, r.columns[0]!);
    const g = r.groupBy ? col(ds, r.groupBy) : null;
    const keys = ds.rowIds.map((_, i) => (g ? key(g, i) : c.meta.name));
    const groups = labelsOf(keys);
    const gi = new Map(groups.map((x, i) => [x, i]));
    const all = ds.rowIds.map((_, i) => i).filter((i) => num(c, i) !== null && keys[i] !== null);
    const seed = BigInt(String(r.options.seed));
    const { rows, sampled } = sampleRows(ctx.exports, all, MAX_POINTS, seed);
    const width = r.options.width as number;
    const points: StripData["points"] = [];
    if (r.options.layout === "jitter") {
      seedPrng(ctx.exports, seed);
      selectStream(ctx.exports, "sample");
      for (const i of rows) points.push([gi.get(keys[i]!)! + (ctx.exports.prngNextF64() * 2 - 1) * width, num(c, i)!, i]);
    } else {
      const vals = rows.map((i) => num(c, i)!);
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of vals) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
      const dv = (hi - lo || 1) / 80; // vertical collision distance
      const dx = width / 12; // horizontal step
      for (let k = 0; k < groups.length; k++) {
        const mine = rows.filter((i) => gi.get(keys[i]!) === k);
        const order = argsortWasm(ctx.exports, mine.map((i) => num(c, i)!));
        const placed: Array<[number, number]> = [];
        for (const o of order) {
          const i = mine[o]!;
          const v = num(c, i)!;
          let off = 0;
          for (let t = 0; t < 400; t++) {
            off = t === 0 ? 0 : (t % 2 ? 1 : -1) * Math.ceil(t / 2) * dx;
            if (Math.abs(off) > width) {
              off = Math.sign(off) * width;
              break;
            }
            if (!placed.some(([pv, po]) => Math.abs(pv - v) < dv && Math.abs(po - off) < dx * 0.99)) break;
          }
          placed.push([v, off]);
          points.push([k + off, v, i]);
        }
      }
    }
    return { column: c.meta.name, groups, points, layout: r.options.layout as "jitter" | "swarm", sampled };
  },
  toEcharts: (d) => ({
    ...base(`${d.layout === "swarm" ? "Swarm" : "Strip"} plot: ${d.column}${d.sampled ? ` (sample of ${MAX_POINTS})` : ""}`),
    xAxis: { type: "value", min: -0.5, max: d.groups.length - 0.5, interval: 1, axisLabel: { formatter: (v: number) => d.groups[Math.round(v)] ?? "" }, splitLine: { show: false } },
    yAxis: vAxis(d.column),
    series: [{ type: "scatter", symbolSize: 5, data: d.points.map((p) => [p[0], p[1]]), itemStyle: { opacity: 0.7 } }],
  }),
};

// ── line / run sequence ──────────────────────────────────────────────────
interface LineData {
  xName: string;
  x: number[];
  series: Array<{ name: string; y: Array<number | null> }>;
  rowIndices: number[];
}
const line: ChartSpec<LineData> = {
  kind: "line",
  label: "Line / run-sequence plot",
  purpose: "data",
  doc: "Values in row order (run sequence) or ordered by an x column; gaps where values are missing.",
  inputs: { columns: { min: 1, max: 6, numeric: true }, needs: ["dataset"] },
  options: [{ name: "xColumn", type: "string", default: "", doc: "Empty: row order." }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cols = r.columns.map((x) => col(ds, x));
    let rows = ds.rowIds.map((_, i) => i);
    let x: number[];
    let xName = "row";
    const xc = (r.options.xColumn as string) ? col(ds, r.options.xColumn as string) : null;
    if (xc) {
      rows = rows.filter((i) => num(xc, i) !== null);
      const o = argsortWasm(ctx.exports, rows.map((i) => num(xc, i)!));
      rows = o.map((k) => rows[k]!);
      x = rows.map((i) => num(xc, i)!);
      xName = xc.meta.name;
    } else x = rows.map((i) => i + 1);
    return { xName, x, series: cols.map((c) => ({ name: c.meta.name, y: rows.map((i) => num(c, i)) })), rowIndices: rows };
  },
  toEcharts: (d) => ({
    ...base(d.xName === "row" ? "Run-sequence plot" : `Line plot over ${d.xName}`),
    ...(d.series.length > 1 ? { legend: { bottom: 0 } } : {}),
    tooltip: { trigger: "axis" },
    xAxis: vAxis(d.xName),
    yAxis: vAxis(),
    series: d.series.map((s) => ({ name: s.name, type: "line", showSymbol: d.x.length <= 200, connectNulls: false, data: d.x.map((xv, i) => [xv, s.y[i]]) })),
  }),
};

// ── grouped box plot ─────────────────────────────────────────────────────
interface BoxData {
  column: string;
  groups: string[];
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
    const groups = labelsOf(keys).slice(0, 50);
    const boxes = groups.map((lab) => {
      const v = ds.rowIds.map((_, i) => i).filter((i) => keys[i] === lab && num(c, i) !== null).map((i) => num(c, i)!);
      if (!v.length) return { q1: NaN, q2: NaN, q3: NaN, low: NaN, high: NaN, outliers: [], n: 0 };
      return { ...boxStats(ctx.exports, v), n: v.length };
    });
    return { column: c.meta.name, groups, boxes };
  },
  toEcharts: (d) => ({
    ...base(`Box plots: ${d.column} by group`),
    xAxis: { type: "category", data: d.groups.map((g, i) => `${g} (n=${d.boxes[i]!.n})`) },
    yAxis: vAxis(d.column),
    series: [
      { type: "boxplot", data: d.boxes.map((b) => [b.low, b.q1, b.q2, b.q3, b.high]) },
      { type: "scatter", symbolSize: 5, data: d.boxes.flatMap((b, i) => b.outliers.map((o) => [i, o])) },
    ],
  }),
};

// ── mean ± CI ────────────────────────────────────────────────────────────
interface MeanCiData {
  column: string;
  level: number;
  groups: string[];
  stats: Array<{ mean: number; low: number; high: number; n: number } | null>;
}
const meanCiChart: ChartSpec<MeanCiData> = {
  kind: "mean_ci",
  label: "Means with confidence intervals",
  purpose: "data",
  doc: "Group means with two-sided Student-t confidence intervals.",
  inputs: { columns: { min: 1, max: 1, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [{ name: "level", type: "number", default: 0.95, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const c = col(ds, r.columns[0]!);
    const g = r.groupBy ? col(ds, r.groupBy) : null;
    const keys = ds.rowIds.map((_, i) => (g ? key(g, i) : c.meta.name));
    const groups = labelsOf(keys).slice(0, 50);
    const stats = groups.map((lab) => {
      const v = ds.rowIds.map((_, i) => i).filter((i) => keys[i] === lab && num(c, i) !== null).map((i) => num(c, i)!);
      if (v.length < 2) return null;
      const m = meanCi(ctx.exports, v, r.options.level as number);
      return { mean: m.mean, low: m.low, high: m.high, n: v.length };
    });
    return { column: c.meta.name, level: r.options.level as number, groups, stats };
  },
  toEcharts: (d) => {
    const c = pal();
    return {
      ...base(`Mean of ${d.column} with ${Math.round(d.level * 100)}% CI`),
      xAxis: { type: "category", data: d.groups },
      yAxis: vAxis(d.column),
      series: [
        {
          type: "custom",
          renderItem: (_p: unknown, api: Api) => {
            const lo = api.coord([api.value(0), api.value(1)]);
            const hi = api.coord([api.value(0), api.value(2)]);
            const w = 8;
            return { type: "group", children: [{ type: "line", shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style: { stroke: c.black, lineWidth: 1.5 } }, { type: "line", shape: { x1: lo[0]! - w, y1: lo[1], x2: lo[0]! + w, y2: lo[1] }, style: { stroke: c.black } }, { type: "line", shape: { x1: hi[0]! - w, y1: hi[1], x2: hi[0]! + w, y2: hi[1] }, style: { stroke: c.black } }] };
          },
          data: d.stats.flatMap((s, i) => (s ? [[i, s.low, s.high]] : [])),
        },
        { type: "scatter", symbolSize: 9, data: d.stats.flatMap((s, i) => (s ? [[i, s.mean]] : [])) },
      ],
    } as EChartsOption;
  },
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
    const sz = (i: number) => (d.size ? 4 + (16 * (d.size.values[i]! - smin)) / (smax - smin || 1) : 7);
    const point = (i: number) => [d.x[i]!, d.y[i]!, d.color && "values" in d.color ? d.color.values[i]! : 0];
    const idx = d.x.map((_, i) => i);
    const series: Array<Record<string, unknown>> = [];
    if (d.color && "labels" in d.color) {
      const cl = d.color;
      cl.labels.forEach((lab, k) => series.push({ name: lab, type: "scatter", data: idx.filter((i) => cl.codes[i] === k).map((i) => ({ value: point(i), symbolSize: sz(i) })), itemStyle: { opacity: 0.75 } }));
    } else series.push({ type: "scatter", data: idx.map((i) => ({ value: point(i), symbolSize: sz(i) })), itemStyle: { opacity: 0.75 } });
    if (d.trend) series.push({ name: d.trend.kind === "ols" ? `OLS: y = ${d.trend.intercept!.toPrecision(4)} + ${d.trend.slope!.toPrecision(4)}·x` : "LOWESS", type: "line", showSymbol: false, data: d.trend.x.map((v, i) => [v, d.trend!.y[i]!]), lineStyle: { color: c.red, width: 2 } });
    return {
      ...base(`${d.yName} vs ${d.xName}${d.sampled ? ` (sample of ${MAX_POINTS})` : ""}`),
      ...(series.length > 1 ? { legend: { bottom: 0 } } : {}),
      xAxis: vAxis(d.xName),
      yAxis: vAxis(d.yName),
      ...(d.color && "values" in d.color ? { visualMap: { dimension: 2, min: d.color.values.reduce((m, v) => Math.min(m, v), Infinity), max: d.color.values.reduce((m, v) => Math.max(m, v), -Infinity), seriesIndex: 0, right: 0, top: "middle", text: [d.color.name, ""], inRange: { color: [c.white, c.blue] } } } : {}),
      series,
    } as EChartsOption;
  },
};

// ── 2-D histogram / density ──────────────────────────────────────────────
interface Grid2d {
  xName: string;
  yName: string;
  mode: "histogram" | "kde";
  xCenters: number[];
  yCenters: number[];
  /** ny × nx */
  z: number[];
  n: number;
}
const hist2dChart: ChartSpec<Grid2d> = {
  kind: "hist2d",
  label: "2-D histogram / density",
  purpose: "data",
  doc: "Counts in a grid of rectangles, or a product-Gaussian kernel density (Scott bandwidth per axis).",
  inputs: { columns: { min: 2, max: 2, numeric: true }, needs: ["dataset"] },
  options: [
    { name: "mode", type: "enum", default: "histogram", choices: ["histogram", "kde"] },
    { name: "bins", type: "int", default: 30, min: 2, max: 200 },
  ],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const xc = col(ds, r.columns[0]!);
    const yc = col(ds, r.columns[1]!);
    const rows = ds.rowIds.map((_, i) => i).filter((i) => num(xc, i) !== null && num(yc, i) !== null);
    const x = rows.map((i) => num(xc, i)!);
    const y = rows.map((i) => num(yc, i)!);
    if (x.length < 2) throw new Error("Needs at least two complete rows.");
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < x.length; i++) {
      x0 = Math.min(x0, x[i]!);
      x1 = Math.max(x1, x[i]!);
      y0 = Math.min(y0, y[i]!);
      y1 = Math.max(y1, y[i]!);
    }
    if (x1 === x0) x1 = x0 + 1;
    if (y1 === y0) y1 = y0 + 1;
    const b = r.options.bins as number;
    if (r.options.mode === "histogram") {
      const z = hist2d(ctx.exports, x, y, b, b, [x0, x1], [y0, y1]);
      const centers = (a: number, c: number) => linspace(a + (c - a) / (2 * b), c - (c - a) / (2 * b), b);
      return { xName: xc.meta.name, yName: yc.meta.name, mode: "histogram", xCenters: centers(x0, x1), yCenters: centers(y0, y1), z, n: x.length };
    }
    const hx = kdeBandwidth(ctx.exports, x, "scott");
    const hy = kdeBandwidth(ctx.exports, y, "scott");
    const gx = linspace(x0 - 2 * hx, x1 + 2 * hx, b);
    const gy = linspace(y0 - 2 * hy, y1 + 2 * hy, b);
    return { xName: xc.meta.name, yName: yc.meta.name, mode: "kde", xCenters: gx, yCenters: gy, z: kde2d(ctx.exports, x, y, gx, gy, hx, hy), n: x.length };
  },
  toEcharts: (d) => {
    const c = pal();
    const nx = d.xCenters.length;
    const data = d.z.map((v, t) => [t % nx, Math.floor(t / nx), v]);
    const max = d.z.reduce((m, v) => Math.max(m, v), 0);
    return {
      ...base(`${d.mode === "histogram" ? "2-D histogram" : "2-D density"}: ${d.yName} vs ${d.xName} (n=${d.n})`),
      grid: { left: 70, right: 90, top: 48, bottom: 56 },
      xAxis: { type: "category", name: d.xName, data: d.xCenters.map((v) => v.toPrecision(3)) },
      yAxis: { type: "category", name: d.yName, data: d.yCenters.map((v) => v.toPrecision(3)) },
      visualMap: { min: 0, max: max || 1, calculable: true, right: 0, top: "middle", inRange: { color: [c.white, c.blue] } },
      series: [{ type: "heatmap", data }],
    } as EChartsOption;
  },
};

// ── grouped / stacked bars and contingency heatmap ───────────────────────
interface CrossData {
  rowName: string;
  colName: string;
  rows: string[];
  cols: string[];
  /** rows × cols counts */
  counts: number[][];
}
function crossCompute(ctx: { exports: EngineExports; dataset?: CanonicalDataset }, a: string, b: string | null): CrossData {
  const ds = ctx.dataset!;
  if (!b) throw new Error("Choose a second categorical column (group by).");
  const ca = col(ds, a);
  const cb = col(ds, b);
  const ka = ds.rowIds.map((_, i) => key(ca, i));
  const kb = ds.rowIds.map((_, i) => key(cb, i));
  const ok = ds.rowIds.map((_, i) => i).filter((i) => ka[i] !== null && kb[i] !== null);
  const rows = labelsOf(ok.map((i) => ka[i]!)).slice(0, 60);
  const cols = labelsOf(ok.map((i) => kb[i]!)).slice(0, 30);
  const mr = new Map(rows.map((x, k) => [x, k]));
  const mc = new Map(cols.map((x, k) => [x, k]));
  const keep = ok.filter((i) => mr.has(ka[i]!) && mc.has(kb[i]!));
  const flat = keep.length ? contingency(ctx.exports, keep.map((i) => mr.get(ka[i]!)!), keep.map((i) => mc.get(kb[i]!)!), rows.length, cols.length) : new Array<number>(rows.length * cols.length).fill(0);
  return { rowName: ca.meta.name, colName: cb.meta.name, rows, cols, counts: rows.map((_, r) => flat.slice(r * cols.length, (r + 1) * cols.length)) };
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
    const totals = d.counts.map((row) => row.reduce((s, v) => s + v, 0));
    return {
      ...base(`${d.rowName} by ${d.colName}${mode === "percent" ? " (% of each bar)" : ""}`),
      legend: { bottom: 0 },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: d.rows },
      yAxis: { type: "value", name: mode === "percent" ? "%" : "count", ...(mode === "percent" ? { max: 100 } : { minInterval: 1 }) },
      series: d.cols.map((c, j) => ({ name: c, type: "bar", ...(mode !== "grouped" ? { stack: "all" } : {}), data: d.counts.map((row, i) => (mode === "percent" ? (totals[i] ? (100 * row[j]!) / totals[i]! : 0) : row[j]!)) })),
    } as EChartsOption;
  },
};
const contingencyHeatmap: ChartSpec<CrossData> = {
  kind: "contingency_heatmap",
  label: "Contingency table heatmap",
  purpose: "data",
  doc: "Cross-tabulated counts of two categorical columns.",
  inputs: { columns: { min: 1, max: 1, numeric: false }, groupBy: true, needs: ["dataset"] },
  options: [],
  compute: (ctx, r) => crossCompute(ctx, r.columns[0]!, r.groupBy),
  toEcharts: (d) => {
    const c = pal();
    const max = Math.max(1, ...d.counts.flat());
    return {
      ...base(`Counts: ${d.rowName} × ${d.colName}`),
      grid: { left: 100, right: 30, top: 48, bottom: 80 },
      xAxis: { type: "category", name: d.colName, data: d.cols },
      yAxis: { type: "category", name: d.rowName, data: d.rows, inverse: true },
      visualMap: { min: 0, max, show: false, inRange: { color: [c.white, c.blue] } },
      series: [{ type: "heatmap", data: d.counts.flatMap((row, i) => row.map((v, j) => ({ value: [j, i, v], label: { color: v > max * 0.6 ? c.white : c.black } }))), label: { show: true } }],
    } as EChartsOption;
  },
};

// ── parallel coordinates ─────────────────────────────────────────────────
interface ParallelData {
  columns: string[];
  rows: number[][];
  groups: { name: string; labels: string[]; codes: number[] } | null;
  rowIndices: number[];
  sampled: boolean;
}
const parallel: ChartSpec<ParallelData> = {
  kind: "parallel",
  label: "Parallel coordinates",
  purpose: "data",
  doc: "One polyline per row across 2–12 numeric axes, optionally coloured by a group.",
  inputs: { columns: { min: 2, max: 12, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [{ name: "maxRows", type: "int", default: LARGE_DATA.LINE_ROWS_SAMPLE, min: 10 }, { name: "seed", type: "seed", default: "0" }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cs = r.columns.map((x) => col(ds, x));
    const g = r.groupBy ? col(ds, r.groupBy) : null;
    const ok = ds.rowIds.map((_, i) => i).filter((i) => cs.every((c) => num(c, i) !== null) && (!g || g.valid[i]));
    const { rows, sampled } = sampleRows(ctx.exports, ok, r.options.maxRows as number, BigInt(String(r.options.seed)));
    let groups: ParallelData["groups"] = null;
    if (g) {
      const labels = labelsOf(rows.map((i) => key(g, i)));
      const m = new Map(labels.map((l, k) => [l, k]));
      groups = { name: g.meta.name, labels, codes: rows.map((i) => m.get(key(g, i)!)!) };
    }
    return { columns: cs.map((c) => c.meta.name), rows: rows.map((i) => cs.map((c) => num(c, i)!)), groups, rowIndices: rows, sampled };
  },
  toEcharts: (d) => ({
    ...base(`Parallel coordinates${d.sampled ? " (sample)" : ""}`),
    ...(d.groups ? { legend: { bottom: 0 } } : {}),
    parallelAxis: d.columns.map((c, k) => ({ dim: k, name: c, scale: true })),
    parallel: { left: 60, right: 60, top: 60, bottom: 60 },
    series: d.groups
      ? d.groups.labels.map((lab, k) => ({ name: lab, type: "parallel", lineStyle: { width: 1, opacity: 0.35 }, data: d.rows.filter((_, i) => d.groups!.codes[i] === k) }))
      : [{ type: "parallel", lineStyle: { width: 1, opacity: 0.3 }, data: d.rows }],
  }) as EChartsOption,
};

// ── pair plot with diagonal densities and hue ────────────────────────────
interface PairData {
  columns: string[];
  values: number[][];
  hue: { name: string; labels: string[]; codes: number[] } | null;
  /** Diagonal: per column, the KDE grid and one density per hue level (or one). */
  diagonal: Array<{ grid: number[]; densities: number[][] }>;
  rowIndices: number[];
  sampled: boolean;
}
const pairPlot: ChartSpec<PairData> = {
  kind: "pair_plot",
  label: "Pair plot",
  purpose: "data",
  doc: "Scatter of every pair of 2–5 numeric columns, kernel densities on the diagonal, optional hue by a category.",
  inputs: { columns: { min: 2, max: 5, numeric: true }, groupBy: true, needs: ["dataset"] },
  options: [{ name: "maxRows", type: "int", default: LARGE_DATA.LINE_ROWS_SAMPLE, min: 10 }, { name: "seed", type: "seed", default: "0" }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cs = r.columns.map((x) => col(ds, x));
    const g = r.groupBy ? col(ds, r.groupBy) : null;
    const ok = ds.rowIds.map((_, i) => i).filter((i) => cs.every((c) => num(c, i) !== null) && (!g || g.valid[i]));
    const { rows, sampled } = sampleRows(ctx.exports, ok, r.options.maxRows as number, BigInt(String(r.options.seed)));
    const values = cs.map((c) => rows.map((i) => num(c, i)!));
    let hue: PairData["hue"] = null;
    if (g) {
      const labels = labelsOf(rows.map((i) => key(g, i))).slice(0, 10);
      const m = new Map(labels.map((l, k) => [l, k]));
      hue = { name: g.meta.name, labels, codes: rows.map((i) => m.get(key(g, i)!) ?? -1) };
    }
    const diagonal = values.map((v) => {
      const groupsV = hue ? hue.labels.map((_, k) => v.filter((_, i) => hue!.codes[i] === k)) : [v];
      const hs = groupsV.map((gv) => (gv.length >= 2 ? kdeBandwidth(ctx.exports, gv, "scott") : 1));
      let lo = Infinity;
      let hi = -Infinity;
      for (const x of v) {
        lo = Math.min(lo, x);
        hi = Math.max(hi, x);
      }
      const pad = 2 * Math.max(...hs);
      const grid = linspace(lo - pad, hi + pad, 64);
      return { grid, densities: groupsV.map((gv, k) => (gv.length ? gaussianKde(ctx.exports, gv, grid, hs[k]!) : grid.map(() => 0))) };
    });
    return { columns: cs.map((c) => c.meta.name), values, hue, diagonal, rowIndices: rows, sampled };
  },
  toEcharts: (d) => {
    const n = d.columns.length;
    const cell = 100 / n;
    const grids: Array<Record<string, unknown>> = [];
    const xAxes: Array<Record<string, unknown>> = [];
    const yAxes: Array<Record<string, unknown>> = [];
    const series: Array<Record<string, unknown>> = [];
    const levels = d.hue ? d.hue.labels : ["all"];
    for (let row = 0; row < n; row++) {
      for (let colI = 0; colI < n; colI++) {
        const gi = row * n + colI;
        grids.push({ left: `${colI * cell + 4}%`, top: `${row * cell + 8}%`, width: `${cell - 5}%`, height: `${cell - 6}%` });
        xAxes.push({ type: "value", scale: true, gridIndex: gi, show: row === n - 1, name: row === n - 1 ? d.columns[colI] : undefined, nameLocation: "middle", nameGap: 22 });
        yAxes.push({ type: "value", scale: row !== colI, gridIndex: gi, show: colI === 0 && row !== colI, name: colI === 0 ? d.columns[row] : undefined, nameLocation: "middle", nameGap: 30 });
        levels.forEach((lab, k) => {
          if (row === colI) {
            const dg = d.diagonal[row]!;
            series.push({ name: lab, type: "line", xAxisIndex: gi, yAxisIndex: gi, showSymbol: false, data: dg.grid.map((x, i) => [x, dg.densities[k]![i]!]), areaStyle: { opacity: 0.15 } });
          } else {
            const idx = d.values[0]!.map((_, i) => i).filter((i) => !d.hue || d.hue.codes[i] === k);
            series.push({ name: lab, type: "scatter", xAxisIndex: gi, yAxisIndex: gi, symbolSize: 3, data: idx.map((i) => [d.values[colI]![i]!, d.values[row]![i]!]), itemStyle: { opacity: 0.6 } });
          }
        });
      }
    }
    return { ...base(`Pair plot (n=${d.values[0]?.length ?? 0}${d.sampled ? ", sample" : ""})`), ...(d.hue ? { legend: { bottom: 0, data: d.hue.labels } } : {}), grid: grids, xAxis: xAxes, yAxis: yAxes, series } as EChartsOption;
  },
};

// ── missing-value matrix ─────────────────────────────────────────────────
interface MissingMatrix {
  columns: string[];
  rowIndices: number[];
  /** rows × columns: true = missing */
  missing: boolean[][];
  nRows: number;
}
const missingMatrix: ChartSpec<MissingMatrix> = {
  kind: "missing_matrix",
  label: "Missing-value matrix",
  purpose: "data",
  doc: "Which cells are missing, row by row (evenly spaced rows above maxRows), to spot patterns.",
  inputs: { columns: { min: 0, max: 200, numeric: false }, needs: ["dataset"] },
  options: [{ name: "maxRows", type: "int", default: 400, min: 10 }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cs = r.columns.length ? r.columns.map((x) => col(ds, x)) : ds.columns;
    const n = ds.rowIds.length;
    const m = Math.min(n, r.options.maxRows as number);
    const rows = Array.from({ length: m }, (_, k) => (m === n ? k : Math.floor((k * (n - 1)) / Math.max(1, m - 1))));
    return { columns: cs.map((c) => c.meta.name), rowIndices: rows, missing: rows.map((i) => cs.map((c) => !c.valid[i])), nRows: n };
  },
  toEcharts: (d) => {
    const c = pal();
    return {
      ...base(`Missing values (${d.rowIndices.length} of ${d.nRows} rows)`),
      grid: { left: 60, right: 20, top: 48, bottom: 90 },
      xAxis: { type: "category", data: d.columns, axisLabel: { rotate: d.columns.length > 8 ? 40 : 0 } },
      yAxis: { type: "category", name: "row", data: d.rowIndices.map((i) => String(i + 1)), inverse: true, axisLabel: { interval: Math.max(0, Math.floor(d.rowIndices.length / 20) - 1) } },
      visualMap: { type: "piecewise", show: false, dimension: 2, pieces: [{ value: 0, color: c.white }, { value: 1, color: c.black }] },
      series: [{ type: "heatmap", data: d.missing.flatMap((row, i) => row.map((miss, j) => [j, i, miss ? 1 : 0])) }],
    } as EChartsOption;
  },
};

// ── row payloads (8.4): which dataset rows sit behind a drawn point ──────
const idsOf = (ctx: { dataset?: CanonicalDataset }, idx: number[]) => idx.map((i) => ctx.dataset?.rowIds[i] ?? String(i));
strip.rowsAt = (d, p, ctx) => (p.seriesIndex === 0 && d.points[p.dataIndex] ? idsOf(ctx, [d.points[p.dataIndex]![2]]) : []);
line.rowsAt = (d, p, ctx) => (p.seriesIndex < d.series.length && d.rowIndices[p.dataIndex] !== undefined ? idsOf(ctx, [d.rowIndices[p.dataIndex]!]) : []);
scatterPlus.rowsAt = (d, p, ctx) => {
  const idx = d.x.map((_, i) => i);
  const members = d.color && "labels" in d.color ? (p.seriesIndex < d.color.labels.length ? idx.filter((i) => (d.color as { codes: number[] }).codes[i] === p.seriesIndex) : []) : p.seriesIndex === 0 ? idx : [];
  const i = members[p.dataIndex];
  return i === undefined ? [] : idsOf(ctx, [d.rowIndices[i]!]);
};
parallel.rowsAt = (d, p, ctx) => {
  const idx = d.rows.map((_, i) => i);
  const members = d.groups ? idx.filter((i) => d.groups!.codes[i] === p.seriesIndex) : p.seriesIndex === 0 ? idx : [];
  const i = members[p.dataIndex];
  return i === undefined ? [] : idsOf(ctx, [d.rowIndices[i]!]);
};
missingMatrix.rowsAt = (d, p, ctx) => {
  const r = d.rowIndices[Math.floor(p.dataIndex / Math.max(d.columns.length, 1))];
  return r === undefined ? [] : idsOf(ctx, [r]);
};

for (const s of [kde, strip, line, boxGrouped, meanCiChart, scatterPlus, hist2dChart, groupedBars, contingencyHeatmap, parallel, pairPlot, missingMatrix] as ChartSpec<unknown>[]) registerChart(s);
