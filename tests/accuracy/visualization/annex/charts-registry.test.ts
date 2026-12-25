/** Chart registry (8.1) and rendering fixes (8.2). */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as echarts from "echarts";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { computeChart, listCharts } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import { setPaletteFromCssText, chartPalette } from "../../../../src/styles/palette";
import type { HexbinChart, HistogramChart, ViolinChart } from "../../../../src/charts/types";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(3);
const g = () => r() + r() + r() + r() - 2;
const N = 200;
const X = Array.from({ length: N }, () => g() * 3 + 10);
const Y = X.map((x) => 0.5 * x + g() * 40);
const Z = X.map((x) => -x + g());
const G = X.map(() => ["a", "b", "c"][Math.floor(r() * 3)]!);
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });

type Api = { value: (d: number) => number; coord: (v: number[]) => number[]; size: (v: number[]) => number[]; style: () => object; visual: () => string };
const mockApi = (row: number[]): Api => ({ value: (d) => row[d]!, coord: (v) => [v[0]! * 100, -v[1]! * 100], size: () => [100, 100], style: () => ({}), visual: () => "c" });
const series0 = (o: unknown) => ((o as { series: Array<Record<string, unknown>> }).series)[0]!;
const svg = (option: unknown) => {
  const c = echarts.init(null, null, { renderer: "svg", ssr: true, width: 600, height: 400 });
  c.setOption(option as echarts.EChartsOption);
  const s = c.renderToSVGString();
  c.dispose();
  return s;
};

describe("chart registry and rendering fixes", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "d", rowCount: N, columns: [fcol("x", X), fcol("y", Y), fcol("z", Z), scol("g", G)] });
  });
  const ctx = () => ({ exports: ex, dataset: ds });

  it("the 14 kinds of the first Charts page are registered (profile table moved to profiling); every data chart renders to SVG", () => {
    const kinds = listCharts().map((c) => c.kind);
    for (const k of ["histogram", "boxplot", "missing_bars", "scatter", "categorical_bars", "ecdf", "qq_normal", "violin", "hexbin", "pair_plot", "dendrogram", "residual_vs_feature", "metric_bars", "correlation_heatmap"]) expect(kinds).toContain(k);
    expect(kinds).not.toContain("profile_table");
    const req: Record<string, { columns?: string[]; groupBy?: string }> = {
      histogram: { columns: ["x"] }, boxplot: { columns: ["x"] }, missing_bars: {}, scatter: { columns: ["x", "y"] }, categorical_bars: { columns: ["g"] }, ecdf: { columns: ["x"] }, qq_normal: { columns: ["x"] },
      violin: { columns: ["y"], groupBy: "g" }, kde: { columns: ["y"] }, strip: { columns: ["y"] }, line: { columns: ["y"] }, box_grouped: { columns: ["y"] }, mean_ci: { columns: ["y"] }, scatter_trend: { columns: ["x", "y"] }, hist2d: { columns: ["x", "y"] },
      grouped_bars: { columns: ["g"], groupBy: "g" }, contingency_heatmap: { columns: ["g"], groupBy: "g" }, parallel: { columns: ["x", "y"] }, missing_matrix: {}, k_distance: { columns: ["x", "y"] }, hexbin: { columns: ["x", "y"] }, pair_plot: { columns: ["x", "y", "z"] }, dendrogram: { columns: ["x", "y"] }, correlation_heatmap: { columns: ["x", "y", "z"] },
    };
    for (const c of listCharts("data")) {
      const out = computeChart(c.kind, ctx(), req[c.kind] ?? {});
      expect(svg(out.option), c.kind).toMatch(/^<svg/);
    }
    expect(() => computeChart("scatter", ctx(), { columns: ["x"] })).toThrow(/needs 2 column/);
    expect(() => computeChart("metric_bars", ctx())).toThrow(/trained model/);
  });

  it("histogram: edge-to-edge rectangles over the bin edges; value axes use scale except count axes", () => {
    const out = computeChart("histogram", ctx(), { columns: ["x"], options: { binCount: 7 } });
    const h = out.data as HistogramChart;
    const s = series0(out.option);
    expect(s.type).toBe("custom");
    const data = s.data as number[][];
    data.forEach((d, i) => expect([d[0], d[1]]).toEqual([h.binEdges[i], h.binEdges[i + 1]]));
    const rect = (s.renderItem as (p: unknown, a: Api) => { shape: { x: number; width: number } })(null, mockApi(data[2]!));
    expect(rect.shape.x).toBeCloseTo(h.binEdges[2]! * 100, 9);
    expect(rect.shape.width).toBeCloseTo((h.binEdges[3]! - h.binEdges[2]!) * 100, 9);
    expect((out.option as { yAxis: { scale?: boolean } }).yAxis.scale).toBeUndefined();
    const sc = computeChart("scatter", ctx(), { columns: ["x", "y"] }).option as { xAxis: { scale: boolean }; yAxis: { scale: boolean } };
    expect([sc.xAxis.scale, sc.yAxis.scale]).toEqual([true, true]);
  });

  it("hexbin: true hexagons (six vertices at the hex radius per axis) coloured by count", () => {
    const out = computeChart("hexbin", ctx(), { columns: ["x", "y"], options: { gridSize: 10 } });
    const h = out.data as HexbinChart;
    const s = series0(out.option);
    const row = (s.data as number[][])[0]!;
    const poly = (s.renderItem as (p: unknown, a: Api) => { shape: { points: number[][] } })(null, mockApi(row));
    expect(poly.shape.points.length).toBe(6);
    const rx = h.hexRadius * (h.xRange![1] - h.xRange![0]);
    const ry = h.hexRadius * (h.yRange![1] - h.yRange![0]);
    for (const [px, py] of poly.shape.points) {
      const u = (px! / 100 - row[0]!) / rx;
      const v = (-py! / 100 - row[1]!) / ry;
      expect(Math.hypot(u, v)).toBeCloseTo(1, 9);
    }
    expect((out.option as { visualMap: { dimension: number } }).visualMap.dimension).toBe(2);
  });

  it("violin: mirrored density around each group with the quartile box", () => {
    const out = computeChart("violin", ctx(), { columns: ["y"], groupBy: "g" });
    const v = out.data as ViolinChart;
    expect(v.quartiles!.length).toBe(v.groupLabels.length);
    const s = series0(out.option);
    const grp = (s.renderItem as (p: { dataIndex: number }, a: Api) => { children: Array<{ type: string; shape: { points?: number[][] } }> })({ dataIndex: 1 }, mockApi([1, 0]));
    const pts = grp.children[0]!.shape.points!;
    const n = pts.length / 2;
    for (let i = 0; i < n; i++) expect(pts[i]![0]! - 100).toBeCloseTo(100 - pts[pts.length - 1 - i]![0]!, 9);
    expect(grp.children.map((c) => c.type)).toEqual(["polygon", "rect", "line"]);
  });

  it("correlation: symmetric diverging colour-blind-safe scale; light labels on dark cells", () => {
    const o = computeChart("correlation_heatmap", ctx(), { columns: ["x", "y", "z"] }).option as { visualMap: { min: number; max: number; inRange: { color: string[] } }; series: Array<{ data: Array<{ value: [number, number, number]; label: { color: string } }> }> };
    const p = chartPalette();
    expect([o.visualMap.min, o.visualMap.max]).toEqual([-1, 1]);
    expect(o.visualMap.inRange.color).toEqual(p.diverging);
    const xz = o.series[0]!.data.find((d) => d.value[0] === 2 && d.value[1] === 0)!;
    expect(Math.abs(xz.value[2])).toBeGreaterThan(0.6);
    expect(xz.label.color).toBe(p.white);
  });

  it("model charts: metric small multiples; residuals only for regression", () => {
    const session = { metricKind: "regression", algorithmId: "linear_regression", featureNames: ["x"], targetName: "y", trainMetrics: [{ name: "r2", value: 0.8 }, { name: "rmse", value: 2 }], testMetrics: [{ name: "r2", value: 0.7 }, { name: "rmse", value: 2.5 }] };
    const o = computeChart("metric_bars", { ...ctx(), session: session as never }).option as { grid: unknown[]; yAxis: Array<{ scale: boolean }> };
    expect(o.grid.length).toBe(2);
    expect(o.yAxis.every((a) => a.scale)).toBe(true);
    expect(() => computeChart("residual_vs_feature", { ...ctx(), session: { ...session, metricKind: "classification" } as never }, { columns: ["x"] })).toThrow(/regression/);
  });
});
