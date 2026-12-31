/** Chart documents, large-data policy, annotations, publication export. */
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
import { makeChartDocument, parseChartDocument, renderChartDocument, serializeChartDocument } from "../../../../src/charts/document";
import { applyAnnotations } from "../../../../src/charts/annotations";
import { chartDocumentFromSvg, chartToSvg, mmToPx } from "../../../../src/charts/export";
import { LARGE_DATA, } from "../../../../src/charts/policy";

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

describe("chart documents and export", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
    ds = await createDataset({ id: "w", rowCount: N, columns: [fcol("x", X), fcol("y", Y), scol("g", G)] });
  });

  it("chart documents: stable JSON round trip, validation, re-drawing with annotations and provenance", async () => {
    const doc = makeChartDocument("box_grouped", { columns: ["y"], groupBy: "g" }, { dataset: ds }, { annotations: [{ type: "hline", y: 0, label: "zero" }, { type: "caption", text: "Seeded jitter." }], title: "My strip" });
    const text = serializeChartDocument(doc);
    expect(serializeChartDocument(parseChartDocument(text))).toBe(text);
    expect(() => parseChartDocument(text.replace('"box_grouped"', '"nope"'))).toThrow(/Unknown chart/);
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
    expect(() => applyAnnotations({ series: [] }, [{ type: "vline", x: 1 }])).toThrow(/x and y axes/);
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
