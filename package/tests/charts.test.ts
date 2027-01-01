/**
 * Charts: every chart kind drawn as the core draws it (the same computation, option and SVG), the files (SVG /
 * PNG / PDF / CSV / JSON / HTML) and their embedded document, loading them back, and model outputs as a source.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import * as echarts from "echarts";
import { documentFor, kindsForSource, optionCsv, svgFromDocument } from "../../src/workflow/charts";
import { serializeChartDocument, parseChartDocument } from "../../src/charts/document";
import { chartDocumentFromSvg, mmToPx } from "../../src/charts/export";
import { readPdfChart, readPngText } from "../../src/charts/export-embed";
import { outputsAsRun } from "../../src/charts/outputs-run";
import { computeChartAsync, listCharts, type ChartContext } from "../../src/charts/registry";
import "../../src/charts/specs";
import { setPaletteFromCssText } from "../../src/styles/palette";
import type { EngineExports } from "../../src/engine/types";
import { readArtifact, type ModelOutputsFile } from "../../src/registry/formats";
import { Dataset } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { GradientBoostingClassifier, IsolationForest, KMeans, Lasso, LinearRegression, LogisticRegression, MLP, RandomForestClassifier, Ridge, TrainingResult } from "../src/models/index";
import { Chart, listChartKinds } from "../src/charts/index";
import { OptionError, UnsupportedFormatError, UnsupportedOperationError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";
import { tmpDir } from "./data-helpers";

let ex: EngineExports;
let t: Dataset;
/** Two categorical columns (charts of one category by another). */
let cats: Dataset;
const results: TrainingResult[] = [];
const dir = tmpDir("charts");

beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  setPaletteFromCssText(fs.readFileSync(path.join(repoRoot, "src/styles/palette.css"), "utf8"));
  t = await Dataset.tutorial();
  cats = await Dataset.fromText(["colour,size,n", ...Array.from({ length: 60 }, (_, i) => `${["red", "green", "blue"][i % 3]},${["S", "M"][(i * 7) % 2]},${(i * 13) % 17}`)].join("\n") + "\n", { name: "cats.csv" });
  const none = { features: { exclude: ["id", "diagnosis"] }, protocol: { kind: "none" as const } };
  const small = { features: { include: ["radius_mean", "texture_mean", "smoothness_mean", "compactness_mean"] } };
  results.push(
    await new LogisticRegression().train("diagnosis", t, small),
    await new Ridge().train("area_mean", t, { features: { include: ["radius_mean", "texture_mean"] } }),
    await new LinearRegression().train("area_mean", t, { features: { include: ["radius_mean", "texture_mean"] } }),
    await new Lasso().train("area_mean", t, { features: { include: ["radius_mean", "texture_mean"] }, protocol: { kind: "kfold", nFolds: 3 } }),
    await new RandomForestClassifier({ nEstimators: 20 }).train("diagnosis", t, small),
    await new GradientBoostingClassifier({ nEstimators: 20 }).train("diagnosis", t, small),
    await new MLP({ epochs: 20 }).train("diagnosis", t, small),
    await new KMeans({ nClusters: 3 }).train(null, t, none),
    await new IsolationForest().train(null, t, none),
  );
}, 300_000);
afterAll(() => SpinoML.close());

/** ECharts numbers each chart instance in the SVG's ids and classes (zr0-…, zr1-…): compare without the numbers. */
const same = (svg: string) => svg.replace(/zr\d+-[A-Za-z]+-?\d*/g, "zr-id");
/** Options hold formatter functions: compare their source text. */
const plain = (o: unknown) => JSON.stringify(o, (_k, v) => (typeof v === "function" ? `fn:${String(v)}` : v));

/** The data and request a data chart is drawn with in this test. */
function dataRequest(kind: string): { data: Dataset; columns: string[]; groupBy?: string } {
  const spec = listCharts().find((s) => s.kind === kind)!;
  const c = spec.inputs.columns;
  if (c && !c.numeric && c.min > 0) return { data: cats, columns: ["colour"], ...(spec.inputs.groupBy ? { groupBy: "size" } : {}) };
  const numeric = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"];
  const columns = !c || c.min === 0 ? [] : numeric.slice(0, Math.max(c.min, Math.min(c.max, 2)));
  return { data: t, columns, ...(spec.inputs.groupBy ? { groupBy: "diagnosis" } : {}) };
}

const sizeOf = (c: Chart) => ({ widthMm: c.document.export!.widthMm, heightMm: c.document.export!.heightMm });
/** The core's own drawing of a chart: computeChartAsync, then the SVG with the document. */
async function viaCore(kind: string, ctx: ChartContext, req: { columns: string[]; groupBy: string | null }, options: Record<string, unknown> = {}) {
  const r = await computeChartAsync(kind, ctx, { ...req, options: options as never });
  const doc = documentFor(kind, { ...req, options: options as never }, ctx);
  return { r, svg: (size: object) => svgFromDocument(r.option, { ...doc, export: { ...doc.export!, ...size } }) };
}

/** The ranges of the first axes of an option, drawn by ECharts as a page does. */
function axisRanges(option: unknown): { x: number[]; y: number[] } {
  const e = echarts.init(null, null, { renderer: "svg", ssr: true, width: 640, height: 420 });
  try {
    e.setOption(option as echarts.EChartsOption);
    expect(e.renderToSVGString()).toMatch(/^<svg/);
    const model = (e as unknown as { getModel(): { getComponent(k: string, i: number): { axis?: { scale: { getExtent(): number[] } } } | undefined } }).getModel();
    const of = (k: string) => model.getComponent(k, 0)?.axis?.scale.getExtent() ?? [];
    return { x: of("xAxis"), y: of("yAxis") };
  } finally {
    e.dispose();
  }
}

/** The option of `toJSON` is plain JSON: a page draws it, on the same vertical axis as the package. */
function expectWebOption(c: Chart, label: string): void {
  const option = JSON.parse(JSON.stringify(c.toJSON())).option as { series?: Array<{ type?: string }> };
  expect([option.series ?? []].flat().map((x) => x.type), label).not.toContain("custom");
  const [web, own] = [axisRanges(option), axisRanges(c.option)];
  expect(web.y, label).toEqual(own.y);
}

describe("every chart kind (26)", () => {
  it("data charts: the same values, option and SVG as the core; the document embedded in the SVG", async () => {
    const kinds = kindsForSource("dataset").map((s) => s.kind);
    expect(kinds.length).toBe(9);
    for (const kind of kinds) {
      const { data, ...req } = dataRequest(kind);
      const c = await Chart.create(kind, { dataset: data }, req);
      const ref = await viaCore(kind, { exports: ex, dataset: stateOf(data).ds }, { columns: req.columns, groupBy: req.groupBy ?? null });
      expect(JSON.stringify(c.data), kind).toBe(JSON.stringify(ref.r.data));
      expect(plain(c.option), kind).toBe(plain(ref.r.option));
      const svg = c.toSvg();
      expect(same(svg), kind).toBe(same(ref.svg(sizeOf(c))));
      expectWebOption(c, kind);
      expect(parseChartDocument(chartDocumentFromSvg(svg)!).kind).toBe(kind);
    }
  }, 300_000);

  it("model charts: from a training result, the same as the core draws", async () => {
    const kinds = kindsForSource("run").map((s) => s.kind);
    expect(kinds.length).toBe(17);
    const drawn: string[] = [];
    for (const kind of kinds) {
      for (const r of results) {
        const p = TrainingResult.preparedOf(r);
        const ctx: ChartContext = { exports: ex, run: TrainingResult.resultOf(r), dataset: p.dataset, experiment: { input: p.input, config: p.config } };
        const spec = listCharts().find((s) => s.kind === kind)!;
        const feats = TrainingResult.resultOf(r).featureNames;
        const columns = spec.inputs.columns ? feats.slice(0, spec.inputs.columns.min) : [];
        let ref;
        try {
          ref = await viaCore(kind, ctx, { columns, groupBy: null }, {});
        } catch {
          continue; // Not drawable from this model: another one draws it.
        }
        const c = await Chart.create(kind, { result: r }, { columns });
        expect(plain(c.option), `${kind} (${r.algorithmId})`).toBe(plain(ref.r.option));
        expect(same(c.toSvg()), kind).toBe(same(ref.svg(sizeOf(c))));
        expectWebOption(c, kind);
        drawn.push(kind);
        break;
      }
    }
    expect(drawn.sort()).toEqual([...kinds].sort());
  }, 300_000);

  it("listChartKinds: the 26 kinds with what each needs", async () => {
    const all = listChartKinds();
    expect(all.length).toBe(26);
    expect(listChartKinds("data").length).toBe(9);
    // Each kind says its purpose, and the filter keeps that purpose only.
    for (const k of all) expect(["data", "model"], k.kind).toContain(k.purpose);
    expect(listChartKinds("data").every((k) => k.purpose === "data")).toBe(true);
    expect(listChartKinds("model").every((k) => k.purpose === "model")).toBe(true);
    expect(listChartKinds("data").length + listChartKinds("model").length).toBe(all.length);
    const roc = all.find((k) => k.kind === "roc")!;
    expect([roc.sources, roc.needsTruth]).toEqual([["result", "outputs"], true]);
    expect(all.find((k) => k.kind === "histogram")).toMatchObject({ sources: ["dataset"], columns: { min: 1, max: 1, numeric: true } });
    expect(all.find((k) => k.kind === "learning_curve")).toMatchObject({ sources: ["result"], refits: true });
    expect(all.find((k) => k.kind === "coefficients")!.needsFittedModel).toBe(true);
    expect(all.find((k) => k.kind === "correlation_heatmap")!.options).toMatchObject([{ name: "method", type: "enum", default: "pearson", choices: ["pearson", "spearman", "kendall"] }]);
    await expect(Chart.create("metric_bars", { dataset: t })).rejects.toBeInstanceOf(UnsupportedOperationError);
    expect(all.find((k) => k.kind === "metric_bars")).toMatchObject({ sources: ["result"], columns: null });
  });

  it("metric_bars: the training's own summary, train and test; a cross-validation gives the means", async () => {
    for (const r of [results[0]!, results[1]!, results[3]!]) {
      const d = (await Chart.create("metric_bars", { result: r })).data as { metrics: Array<{ name: string; value: number; direction: string; series: string }>; nSplits: number };
      for (const set of ["train", "test"]) {
        const means = Object.values(r.summary[set] as Record<string, { mean: number }>).map((m) => m.mean);
        expect(d.metrics.filter((m) => m.series === set).map((m) => m.value)).toEqual(means);
      }
      expect(d.nSplits).toBe(r === results[3] ? 3 : 1);
    }
    const d = (await Chart.create("metric_bars", { result: results[1]! })).data as { metrics: Array<{ name: string; direction: string }> };
    expect(d.metrics.filter((m) => /R²|variance/i.test(m.name)).every((m) => m.direction === "higher_better")).toBe(true);
    expect(d.metrics.filter((m) => /MAE|RMSE|error/i.test(m.name)).every((m) => m.direction === "lower_better")).toBe(true);
    await expect(Chart.create("metric_bars", { result: results[7]! })).rejects.toThrow(/regression or classification/);
  });

  it("requests are checked: kind, columns, source, options", async () => {
    await expect(Chart.create("histogrm", { dataset: t })).rejects.toThrow(/did you mean "histogram"/);
    await expect(Chart.create("histogram", { dataset: t })).rejects.toThrow(/needs 1 column/);
    await expect(Chart.create("roc", { dataset: t })).rejects.toThrow(/not drawn from a dataset/);
    await expect(Chart.create("histogram", { result: results[0]! }, { columns: ["radius_mean"] })).rejects.toThrow(/not drawn from a training/);
    await expect(Chart.create("correlation_heatmap", { dataset: t }, { options: { methd: "spearman" } })).rejects.toThrow(/did you mean "method"/);
    await expect(Chart.create("histogram", { dataset: t }, { columns: [999] })).rejects.toThrow(/outside the dataset/);
    await expect(Chart.create("histogram", {})).rejects.toBeInstanceOf(OptionError);
    expect((await Chart.create("histogram", { dataset: t }, { columns: [2] })).document.columns).toEqual([stateOf(t).ds.columns[2]!.meta.name]);
  });

  it("the vertical axis covers the whole shapes: boxes, bars from 0", async () => {
    const of = async (kind: string, more: object = {}) => Chart.create(kind, { dataset: t }, { columns: ["radius_mean"], ...more });
    const values = t.rows().map((r) => r.radius_mean as number);
    expect(axisRanges((await of("histogram")).option).y[0]).toBe(0);
    const box = axisRanges((await of("box_grouped", { groupBy: "diagnosis" })).option).y;
    expect(box[0]!).toBeLessThanOrEqual(Math.min(...values));
    expect(box[1]!).toBeGreaterThanOrEqual(Math.max(...values));
  });

});

describe("files", () => {
  it("svg, png, pdf carry the document; csv is the values; json the document; html a standalone page", async () => {
    const c = await Chart.create("scatter_trend", { dataset: t }, { columns: ["radius_mean", "texture_mean"], title: "Radius and texture" });
    const svg = fs.readFileSync(await c.save(path.join(dir, "s.svg")), "utf8");
    expect(same(svg)).toBe(same(c.toSvg()));
    const png = new Uint8Array(fs.readFileSync(await c.save(path.join(dir, "s.png"), { widthMm: 100, heightMm: 60, scale: 2 })));
    expect([...png.slice(1, 4)].map((b) => String.fromCharCode(b)).join("")).toBe("PNG");
    const width = (png[16]! << 24) | (png[17]! << 16) | (png[18]! << 8) | png[19]!;
    expect(width).toBe(mmToPx(100) * 2);
    const docPng = parseChartDocument(readPngText(png)!);
    expect(docPng.export).toMatchObject({ format: "png", widthMm: 100, heightMm: 60, scale: 2 });
    expect(docPng.title).toBe("Radius and texture");
    const pdf = new Uint8Array(fs.readFileSync(await c.save(path.join(dir, "s.pdf"), { dpi: 192 })));
    expect(new TextDecoder().decode(pdf.slice(0, 5))).toBe("%PDF-");
    expect(parseChartDocument(readPdfChart(pdf)!).export!.scale).toBe(2);
    expect(fs.readFileSync(await c.save(path.join(dir, "s.csv")), "utf8")).toBe(optionCsv(c.option));
    expect(fs.readFileSync(await c.save(path.join(dir, "s.json")), "utf8")).toBe(serializeChartDocument({ ...c.document, export: { ...c.document.export!, format: "svg" } }));
    const drawn = fs.readFileSync(await (await Chart.create("histogram", { dataset: t }, { columns: ["radius_mean"] })).save(path.join(dir, "h.html")), "utf8");
    axisRanges(JSON.parse(/getElementById\("chart"\)\)\.setOption\((\{.*\})\);<\/script>/s.exec(drawn)![1]!));
    const html = fs.readFileSync(await c.save(path.join(dir, "s.html")), "utf8");
    expect(html).toMatch(/^<!DOCTYPE html>/);
    expect(html).toContain("echarts.init(document.getElementById(\"chart\")).setOption(");
    expect(html).not.toMatch(/<script[^>]+src=/);
    await expect(c.save(path.join(dir, "s.gif"))).rejects.toThrow(/ends with \.svg, \.png/);
    await expect(c.save(path.join(dir, "s.png"), { scale: 2, dpi: 300 })).rejects.toThrow(/not both/);
  });

  it("Chart.load: each file drawn again (warnings when the data differs); the Spearman correlation plot holds dataset.correlations", async () => {
    const c = await Chart.create("correlation_heatmap", { dataset: t }, { options: { method: "spearman" } });
    const f = await c.save(path.join(dir, "c.svg"));
    const back = await Chart.load(f, { dataset: t });
    const corr = t.correlations("spearman");
    const data = back.data as { method: string; columnNames: string[]; matrix: Array<Array<number | null>> };
    expect(data.method).toBe("spearman");
    expect(data.columnNames).toEqual(corr.columns);
    expect(data.matrix).toEqual(corr.matrix);
    expect(plain(back.option)).toBe(plain(c.option));
    expect(back.warnings).toEqual([]);
    for (const ext of ["png", "pdf", "json"]) {
      const b = await Chart.load(await c.save(path.join(dir, `c.${ext}`)), { dataset: t });
      expect(plain(b.option), ext).toBe(plain(c.option));
    }
    const other = await Dataset.fromText("a,b\n1,2\n2,1\n3,5\n4,3\n", { name: "o.csv" });
    const w = await Chart.load(f, { dataset: other });
    expect(w.warnings).toContain("The dataset differs from the one this chart was drawn from.");
    fs.writeFileSync(path.join(dir, "plain.svg"), "<svg></svg>");
    await expect(Chart.load(path.join(dir, "plain.svg"), { dataset: t })).rejects.toBeInstanceOf(UnsupportedFormatError);
  });

});

describe("model outputs as a source", () => {
  it("an outputs file draws the model charts it can; the fitted model or the data are asked for when needed", async () => {
    const r = results[0]!;
    const f = await r.saveOutputs(path.join(dir, "lr_outputs.json"));
    const outputs = readArtifact(fs.readFileSync(f, "utf8"), ["training"]).items[0]!.value as ModelOutputsFile;
    const c = await Chart.create("roc", { outputsFile: f });
    const ref = await computeChartAsync("roc", { exports: ex, run: outputsAsRun(outputs, null, ex) }, {});
    expect(plain(c.option)).toBe(plain(ref.option));
    await expect(Chart.create("coefficients", { outputsFile: f })).rejects.toThrow(/reads the fitted model/);
    expect((await Chart.create("coefficients", { outputsFile: f, model: r.model })).kind).toBe("coefficients");
    await expect(Chart.create("learning_curve", { outputsFile: f })).rejects.toThrow(/not drawn from model outputs/);
    // A prediction: its outputs on the predicted rows.
    const p = await r.model.predict(t);
    expect((await Chart.create("confusion", { output: p })).kind).toBe("confusion");
    const noTruth = await Dataset.fromText(fs.readFileSync(path.join(repoRoot, "src/assets/breast-cancer-dataset.csv"), "utf8").split("\n").map((l) => l.split(",").slice(2).join(",")).join("\n"), { name: "x.csv" });
    const q = await r.model.predict(noTruth);
    await expect(Chart.create("roc", { output: q })).rejects.toThrow(/has no target column|have none/);
    await expect(Chart.create("roc", { output: JSON.parse(JSON.stringify(p)) })).rejects.toThrow(/not a copy/);
  });
});

describe("a chart that can't draw every group", () => {
  /** 80 groups, 40 kinds and 2 sides; on each side, each kind has 10 rows of 400. */
  const many = () => Dataset.fromText(`g,kind,side,x\n${Array.from({ length: 800 }, (_, i) => `g${10 + (i % 80)},k${10 + (Math.floor(i / 2) % 40)},${i % 2 ? "A" : "B"},${i % 13}`).join("\n")}\n`);
  const title = (c: Chart) => JSON.stringify(c.option.title);

  it("box plots: the first 50, said in the title and in the warnings, also once saved and loaded", async () => {
    const dataset = await many();
    const box = await Chart.create("box_grouped", { dataset }, { columns: ["x"], groupBy: "g" });
    expect(box.data).toMatchObject({ groupCount: 80, groups: Array.from({ length: 50 }, (_, i) => `g${10 + i}`) });
    expect(title(box)).toContain("x by g (the first 50 of 80)");
    expect(box.warnings).toEqual([expect.stringMatching(/^“g” has 80 groups: the chart shows the first 50/)]);
    const file = path.join(dir, "many-boxes.json");
    await box.save(file);
    expect((await Chart.load(file, { dataset })).warnings).toEqual(box.warnings);
    const two = await Chart.create("box_grouped", { dataset }, { columns: ["x"], groupBy: "side" });
    expect([two.warnings, title(two).includes("first")]).toEqual([[], false]);
  });

  it("grouped bars: the percentages count every row, and “Other” holds the colors that are not drawn", async () => {
    const dataset = await many();
    const bars = await Chart.create("grouped_bars", { dataset }, { columns: ["side"], groupBy: "kind", options: { mode: "percent" } });
    const series = bars.option.series as Array<{ name: string; data: number[] }>;
    expect(series.map((s) => s.name)).toEqual([...Array.from({ length: 30 }, (_, i) => `k${10 + i}`), "Other"]);
    expect([series[0]!.data, series.at(-1)!.data]).toEqual([[2.5, 2.5], [25, 25]]);
    expect(bars.data).toMatchObject({ otherCounts: [100, 100], rowCategories: 2, colCategories: 40 });
    expect(bars.warnings).toEqual([expect.stringMatching(/^“kind” has 40 categories: the chart shows the first 30, in order, and puts the others together in “Other”/)]);
    const wide = await Chart.create("grouped_bars", { dataset }, { columns: ["g"], groupBy: "side" });
    expect((wide.data as { rows: string[] }).rows).toHaveLength(60);
    expect(title(wide)).toContain("(the first 60 of 80)");
    expect(wide.warnings).toEqual([expect.stringMatching(/^“g” has 80 categories: the chart shows the first 60/)]);
  });
});
