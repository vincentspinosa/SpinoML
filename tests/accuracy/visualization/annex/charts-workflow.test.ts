/** Engines plan 8.4: facets, before / after, chart documents, row payloads, large-data policy, annotations, publication export. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as echarts from "echarts";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { computeChart } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import { setPaletteFromCssText } from "../../../../src/styles/palette";
import { compareCharts, facetChart } from "../../../../src/charts/facets";
import { makeChartDocument, parseChartDocument, renderChartDocument, serializeChartDocument } from "../../../../src/charts/document";
import { rowsForSelection, chartLinksRows } from "../../../../src/charts/rows";
import { applyAnnotations } from "../../../../src/charts/annotations";
import { chartDocumentFromSvg, chartToSvg, mmToPx } from "../../../../src/charts/export";
import { LARGE_DATA, largeDataAdvice } from "../../../../src/charts/policy";
import { runExperiment } from "../../../../src/evaluation/protocol";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(9);
const g = () => r() + r() + r() + r() - 2;
const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)].sort() }, values: v, valid: v.map(() => true) });
const svg = (o: unknown) => {
  const c = echarts.init(null, null, { renderer: "svg", ssr: true, width: 800, height: 600 });
  c.setOption(o as echarts.EChartsOption);
  const s = c.renderToSVGString();
  c.dispose();
  return s;
};
const N = 90;
const X = Array.from({ length: N }, () => g() * 3);
const Y = X.map((x) => 2 * x + g());
const G = X.map((_, i) => ["north", "south", "west"][i % 3]!);

describe("chart workflow (8.4)", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "w", rowCount: N, columns: [fcol("x", X), fcol("y", Y), scol("g", G)] });
  });

  it("facets: one panel per level on shared axes; before / after side by side", async () => {
    const f = await facetChart("scatter_trend", { exports: ex, dataset: ds }, { columns: ["x", "y"], options: { trend: "ols" } }, "g");
    expect(f.panels.map((p) => p.label)).toEqual(["g = north", "g = south", "g = west"]);
    expect(f.panels.reduce((s, p) => s + (p.nRows ?? 0), 0)).toBe(N);
    const o = f.option as { grid: unknown[]; xAxis: Array<{ min: number; max: number }>; yAxis: Array<{ min: number }>; series: Array<{ xAxisIndex: number }> };
    expect(o.grid.length).toBe(3);
    expect(new Set(o.xAxis.map((a) => `${a.min}|${a.max}`)).size).toBe(1);
    expect(o.xAxis[0]!.min).toBe(Math.min(...X));
    expect(o.series.map((s) => s.xAxisIndex)).toEqual([0, 0, 1, 1, 2, 2]);
    expect(svg(f.option)).toMatch(/^<svg/);
    const h = await facetChart("hist2d", { exports: ex, dataset: ds }, { columns: ["x", "y"], options: { bins: 8 } }, "g");
    const vm = (h.option as { visualMap: Array<{ max: number; seriesIndex: number[] }> }).visualMap;
    expect(new Set(vm.map((v) => v.max)).size).toBe(1); // one colour scale
    expect(vm.map((v) => v.seriesIndex)).toEqual([[0], [1], [2]]);
    await expect(facetChart("pair_plot", { exports: ex, dataset: ds }, { columns: ["x", "y"] }, "g")).rejects.toThrow(/several plots|not drawn|No facet/);
    const after = await createDataset({ id: "w2", rowCount: N, rowIds: ds.rowIds, columns: [fcol("x", X.map((v) => Math.log1p(Math.abs(v)))), fcol("y", Y), scol("g", G)] });
    const c = await compareCharts("histogram", { exports: ex, dataset: ds }, { exports: ex, dataset: after }, { columns: ["x"] });
    expect((c.option as { grid: unknown[] }).grid.length).toBe(2);
    expect(svg(c.option)).toMatch(/^<svg/);
  });

  it("chart documents: stable JSON round trip, validation, re-drawing with annotations and provenance", async () => {
    const doc = makeChartDocument("strip", { columns: ["y"], groupBy: "g", options: { seed: 12345678901234567890n } }, { dataset: ds }, { annotations: [{ type: "hline", y: 0, label: "zero" }, { type: "caption", text: "Seeded jitter." }], title: "My strip" });
    const text = serializeChartDocument(doc);
    expect(serializeChartDocument(parseChartDocument(text))).toBe(text);
    expect(JSON.parse(text).options.seed).toBe("12345678901234567890");
    expect(() => parseChartDocument(text.replace('"strip"', '"nope"'))).toThrow(/Unknown chart/);
    expect(() => parseChartDocument(text.replace('"hline"', '"zigzag"'))).toThrow(/unknown type/);
    expect(() => parseChartDocument(text.replace('"version": 1', '"version": 9'))).toThrow(/version/);
    const a = await renderChartDocument(parseChartDocument(text), { exports: ex, dataset: ds });
    const b = await renderChartDocument(parseChartDocument(text), { exports: ex, dataset: ds });
    expect(a.data).toEqual(b.data);
    expect(a.warnings).toEqual([]);
    const s = svg(a.option);
    expect(s).toContain("zero");
    expect(s).toContain("Seeded jitter.");
    expect(s).toContain("My strip");
    const other = await createDataset({ id: "o", rowCount: N, columns: [fcol("x", X), fcol("y", Y.map((v) => v + 1)), scol("g", G)] });
    expect((await renderChartDocument(doc, { exports: ex, dataset: other })).warnings[0]).toMatch(/differs/);
    const faceted = await renderChartDocument({ ...doc, facet: { by: "g", columns: 3 } }, { exports: ex, dataset: ds });
    expect((faceted.option as { grid: unknown[] }).grid.length).toBe(3);
    expect(() => applyAnnotations({ series: [] }, [{ type: "vline", x: 1 }])).toThrow(/x and y axes/);
  });

  it("row payloads map clicked / brushed marks to dataset row ids", async () => {
    const st = computeChart("strip", { exports: ex, dataset: ds }, { columns: ["y"], groupBy: "g" });
    const pts = (st.data as { points: Array<[number, number, number]> }).points;
    const p = rowsForSelection("strip", st.data, { exports: ex, dataset: ds }, [{ seriesIndex: 0, dataIndex: [0, 1, 1] }]);
    expect(p.rowIds).toEqual([ds.rowIds[pts[0]![2]]!, ds.rowIds[pts[1]![2]]!]);
    expect(Y[ds.rowIds.indexOf(p.rowIds[0]!)]).toBe(pts[0]![1]);
    const sc = computeChart("scatter_trend", { exports: ex, dataset: ds }, { columns: ["x", "y"], options: { colorBy: "g", trend: "ols" } });
    const q = rowsForSelection("scatter_trend", sc.data, { exports: ex, dataset: ds }, [{ seriesIndex: 1, dataIndex: [0, 1] }, { seriesIndex: 3, dataIndex: [0] }]);
    expect(q.rowIds.every((id) => G[ds.rowIds.indexOf(id)] === "south")).toBe(true);
    expect(q.ignored).toBe(1); // the trend line
    const run = await runExperiment(ex, { dataset: ds, roles: { x: "feature", y: "target", g: "exclude" } }, { algorithmId: "linear_regression", protocol: { kind: "holdout", test: 0.3, seed: 4 } });
    const pv = computeChart("pred_vs_actual", { exports: ex, dataset: ds, run }, {});
    const t = run.splits[0]!.evals.find((e) => e.name !== "train")!;
    expect(rowsForSelection("pred_vs_actual", pv.data, { exports: ex, run }, [{ seriesIndex: 0, dataIndex: [2] }]).rowIds).toEqual([t.rowIds[2]]);
    expect(chartLinksRows("histogram")).toBe(false);
  });

  it("large-data policy: large mode, LTTB, sample advice; publication SVG with the document embedded", async () => {
    const M = 6000;
    const big = await createDataset({ id: "b", rowCount: M, columns: [fcol("u", Array.from({ length: M }, () => g())), fcol("v", Array.from({ length: M }, () => g()))] });
    const sc = computeChart("scatter_trend", { exports: ex, dataset: big }, { columns: ["u", "v"] });
    const s0 = (sc.option as { series: Array<{ large?: boolean; data: unknown[] }> }).series[0]!;
    expect(s0.data.length).toBe(LARGE_DATA.POINT_SAMPLE);
    expect(s0.large).toBe(true);
    const ln = computeChart("line", { exports: ex, dataset: big }, { columns: ["u"] });
    expect((ln.option as { series: Array<{ sampling?: string }> }).series[0]!.sampling).toBe("lttb");
    expect(largeDataAdvice(M)).toMatch(/sample of 5,000/);
    expect(largeDataAdvice(100)).toBeNull();
    const doc = makeChartDocument("histogram", { columns: ["x"] }, { dataset: ds });
    const out = await renderChartDocument(doc, { exports: ex, dataset: ds });
    const file = chartToSvg(out.option, { widthMm: 85, heightMm: 60, fontSize: 8 }, doc);
    expect(file).toMatch(new RegExp(`^<svg[^>]*width="${mmToPx(85)}"`));
    expect(file).toMatch(/font-size:8px|font-size="8"|font:[^;"]*\b8px/);
    const back = parseChartDocument(chartDocumentFromSvg(file)!);
    expect(back.kind).toBe("histogram");
    expect(back.export?.widthMm).toBe(85);
  });
});
