/**
 * Facets and before / after comparison (engines plan 8.4): the same chart drawn per level of a
 * categorical column, or for two datasets / runs, composed into one ECharts option on a grid of
 * panels with optionally shared value axes and colour scales.
 */
import type { EChartsOption } from "echarts";
import type { CanonicalDataset } from "../dataset/types";
import { createDataset } from "../dataset/canonical";
import { chartPalette } from "../styles/palette";
import { computeChartAsync, getChart, type ChartContext, type ChartRequest } from "./registry";
import { LARGE_DATA } from "./policy";

export interface Panel {
  label: string;
  data: unknown;
  option: EChartsOption;
  nRows?: number;
}
export interface FacetOptions {
  /** Panels per row (default ⌈√n⌉). */
  columns?: number;
  /** Same x / y ranges and colour scale in every panel (default true). */
  sharedAxes?: boolean;
  maxPanels?: number;
  title?: string;
}

type Obj = Record<string, unknown>;
const arr = <T>(v: T | T[] | undefined): T[] => (v === undefined ? [] : Array.isArray(v) ? v : [v]);

/** Split the dataset by a categorical column and draw the chart once per level. */
export async function facetChart(kind: string, ctx: ChartContext, req: ChartRequest, facetBy: string, opts: FacetOptions = {}): Promise<{ panels: Panel[]; option: EChartsOption; dropped: string[] }> {
  const ds = ctx.dataset;
  if (!ds) throw new Error("Facets split a dataset: this chart has none.");
  const spec = getChart(kind);
  if (!spec.inputs.needs.includes("dataset") || spec.inputs.needs.includes("run")) throw new Error(`${spec.label} cannot be split into facets (it is drawn from a model run).`);
  const col = ds.columns.find((c) => c.meta.id === facetBy || c.meta.name === facetBy);
  if (!col) throw new Error(`Column "${facetBy}" not found.`);
  const keyOf = (i: number) => (col.valid[i] ? String(col.values[i]) : null);
  const levels = [...new Set(ds.rowIds.map((_, i) => keyOf(i)).filter((k): k is string => k !== null))].sort((a, b) => (Number.isFinite(Number(a)) && Number.isFinite(Number(b)) ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
  const max = Math.min(opts.maxPanels ?? LARGE_DATA.MAX_FACETS, LARGE_DATA.MAX_FACETS);
  const used = levels.slice(0, max);
  const panels: Panel[] = [];
  for (const level of used) {
    const rows = ds.rowIds.map((_, i) => i).filter((i) => keyOf(i) === level);
    const sub = await subset(ds, rows);
    try {
      const r = await computeChartAsync(kind, { ...ctx, dataset: sub }, req);
      panels.push({ label: `${col.meta.name} = ${level}`, data: r.data, option: r.option, nRows: rows.length });
    } catch (e) {
      panels.push({ label: `${col.meta.name} = ${level} (not drawn: ${e instanceof Error ? e.message : String(e)})`, data: null, option: {}, nRows: rows.length });
    }
  }
  const drawn = panels.filter((p) => p.data !== null);
  if (!drawn.length) throw new Error(`No facet could be drawn: ${panels.map((p) => p.label).join("; ")}`);
  return { panels, option: composePanels(drawn, { ...opts, title: opts.title ?? `${spec.label} by ${col.meta.name}` }), dropped: levels.slice(max) };
}

/** The same chart for a "before" and an "after" context (two dataset versions, or two runs), side by side. */
export async function compareCharts(kind: string, before: ChartContext, after: ChartContext, req: ChartRequest, labels: [string, string] = ["Before", "After"], opts: FacetOptions = {}): Promise<{ panels: Panel[]; option: EChartsOption }> {
  const a = await computeChartAsync(kind, before, req);
  const b = await computeChartAsync(kind, after, req);
  const panels: Panel[] = [
    { label: labels[0], data: a.data, option: a.option },
    { label: labels[1], data: b.data, option: b.option },
  ];
  return { panels, option: composePanels(panels, { columns: 2, ...opts, title: opts.title ?? `${getChart(kind).label}: ${labels[0]} vs ${labels[1]}` }) };
}

async function subset(ds: CanonicalDataset, rows: number[]): Promise<CanonicalDataset> {
  return createDataset({
    id: `${ds.id}-facet`,
    rowCount: rows.length,
    rowIds: rows.map((i) => ds.rowIds[i]!),
    columns: ds.columns.map((c) => ({ ...c, values: rows.map((i) => c.values[i]), valid: rows.map((i) => c.valid[i]!) }) as typeof c),
  });
}

/** Numeric x / y extent of one panel's cartesian series (scatter, line, bar, custom with encode). */
function extents(option: EChartsOption): { x: [number, number]; y: [number, number] } {
  const x: [number, number] = [Infinity, -Infinity];
  const y: [number, number] = [Infinity, -Infinity];
  const add = (r: [number, number], v: unknown) => {
    if (typeof v === "number" && Number.isFinite(v)) {
      r[0] = Math.min(r[0], v);
      r[1] = Math.max(r[1], v);
    }
  };
  for (const s of arr(option.series) as Obj[]) {
    if (s.name === "annotations") continue;
    const enc = (s.encode ?? {}) as { x?: number | number[]; y?: number | number[] };
    const xd = arr(enc.x ?? 0);
    const yd = arr(enc.y ?? 1);
    for (const d of arr(s.data as unknown[])) {
      const v = (d && typeof d === "object" && !Array.isArray(d) ? (d as Obj).value : d) as unknown;
      if (!Array.isArray(v)) continue;
      for (const k of xd) add(x, v[k]);
      for (const k of yd) add(y, v[k]);
    }
  }
  return { x, y };
}

/** Compose single-grid chart options into one option with one grid per panel. */
export function composePanels(panels: Panel[], opts: FacetOptions = {}): EChartsOption {
  const c = chartPalette();
  const n = panels.length;
  const cols = Math.max(1, Math.min(opts.columns ?? Math.ceil(Math.sqrt(n)), n));
  const rowsN = Math.ceil(n / cols);
  const shared = opts.sharedAxes ?? true;
  const top0 = 8;
  const bottom0 = 8;
  const cellW = 100 / cols;
  const cellH = (100 - top0 - bottom0) / rowsN;
  const grids: Obj[] = [];
  const xAxes: Obj[] = [];
  const yAxes: Obj[] = [];
  const series: Obj[] = [];
  const visualMaps: Obj[] = [];
  const titles: Obj[] = [{ text: opts.title ?? "", left: "center", top: 4, textStyle: { color: c.black, fontSize: 14, fontWeight: 600 } }];
  const ext = panels.map((p) => extents(p.option));
  const span = (k: "x" | "y"): [number, number] => [Math.min(...ext.map((e) => e[k][0])), Math.max(...ext.map((e) => e[k][1]))];
  const sx = span("x");
  const sy = span("y");
  let legend: Obj | null = null;
  panels.forEach((p, i) => {
    const o = p.option as Obj;
    const g = arr(o.grid as Obj | Obj[]);
    if (g.length > 1 || o.parallel || o.polar || o.radar) throw new Error(`Panel "${p.label}" has several plots and cannot be composed into facets.`);
    const r = Math.floor(i / cols);
    const k = i % cols;
    grids.push({ left: `${k * cellW + 7}%`, top: `${top0 + r * cellH + 5}%`, width: `${cellW - 10}%`, height: `${cellH - 12}%`, containLabel: false });
    titles.push({ text: p.label, left: `${k * cellW + cellW / 2}%`, top: `${top0 + r * cellH}%`, textAlign: "center", textStyle: { color: c.black, fontSize: 12, fontWeight: 500 } });
    const xa: Obj = { ...((arr(o.xAxis as Obj | Obj[])[0] ?? {}) as Obj), gridIndex: i };
    const ya: Obj = { ...((arr(o.yAxis as Obj | Obj[])[0] ?? {}) as Obj), gridIndex: i };
    if (shared) {
      if (xa.type === "value" && Number.isFinite(sx[0])) Object.assign(xa, { min: sx[0], max: sx[1], scale: true });
      if (ya.type === "value" && Number.isFinite(sy[0])) Object.assign(ya, { min: sy[0], max: sy[1], scale: true });
    }
    xAxes.push(xa);
    yAxes.push(ya);
    const first = series.length;
    for (const s of arr(o.series as Obj | Obj[])) series.push({ ...s, xAxisIndex: i, yAxisIndex: i });
    for (const vm of arr(o.visualMap as Obj | Obj[])) {
      const own = arr(vm.seriesIndex as number | number[] | undefined);
      const idx = own.length ? own.map((s) => first + s) : series.slice(first).map((_, j) => first + j);
      visualMaps.push({ ...vm, seriesIndex: idx, ...(i > 0 ? { show: false } : {}) });
    }
    if (!legend && o.legend) legend = o.legend as Obj;
  });
  if (shared && visualMaps.length > 1) {
    const mins = visualMaps.map((v) => v.min).filter((v): v is number => typeof v === "number");
    const maxs = visualMaps.map((v) => v.max).filter((v): v is number => typeof v === "number");
    if (mins.length === visualMaps.length) for (const v of visualMaps) Object.assign(v, { min: Math.min(...mins), max: Math.max(...maxs) });
  }
  const base = panels[0]!.option as Obj;
  return {
    backgroundColor: base.backgroundColor ?? c.white,
    textStyle: base.textStyle ?? { color: c.black },
    color: base.color ?? c.series,
    animation: false,
    tooltip: base.tooltip ?? { trigger: "item" },
    title: titles,
    grid: grids,
    xAxis: xAxes,
    yAxis: yAxes,
    series,
    ...(visualMaps.length ? { visualMap: visualMaps } : {}),
    ...(legend ? { legend: { ...(legend as Obj), bottom: 0 } } : {}),
  } as EChartsOption;
}
