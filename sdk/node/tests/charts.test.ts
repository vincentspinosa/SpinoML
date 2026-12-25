/**
 * Charts (SDK Implementation, Step 11): every chart kind drawn as Visualize Data draws it (the same
 * computation, option and SVG), facets, the files (SVG / PNG / PDF / CSV / JSON / HTML) and their
 * embedded document, loading them back, model outputs as a source, and the dashboard.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { documentFor, kindsForSource, optionCsv, svgFromDocument } from "../../../src/app-core/charts";
import { serializeChartDocument, parseChartDocument } from "../../../src/charts/document";
import { chartDocumentFromSvg, mmToPx } from "../../../src/charts/export";
import { readPdfChart, readPngText } from "../../../src/charts/export-embed";
import { facetChart } from "../../../src/charts/facets";
import { outputsAsRun } from "../../../src/charts/outputs-run";
import { computeChartAsync, listCharts, type ChartContext } from "../../../src/charts/registry";
import "../../../src/charts/specs";
import { setPaletteFromCssText } from "../../../src/styles/palette";
import type { EngineExports } from "../../../src/engine/types";
import { readArtifact, type ModelOutputsFile } from "../../../src/registry/formats";
import { Dataset } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { AgglomerativeClustering, GradientBoostingClassifier, IsolationForest, KMeans, Lasso, LinearRegression, LogisticRegression, MLP, PCA, RandomForestClassifier, Ridge, TrainingResult } from "../src/models/index";
import { Chart, Dashboard, listChartKinds } from "../src/charts/index";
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
    await new Lasso().train("area_mean", t, { features: { include: ["radius_mean", "texture_mean"] }, protocol: { kind: "kfold", n_folds: 3 } }),
    await new RandomForestClassifier({ n_estimators: 20 }).train("diagnosis", t, small),
    await new GradientBoostingClassifier({ n_estimators: 20 }).train("diagnosis", t, small),
    await new MLP({ epochs: 20 }).train("diagnosis", t, small),
    await new KMeans({ n_clusters: 3 }).train(null, t, none),
    await new IsolationForest().train(null, t, none),
    await new PCA().train(null, t, none),
    await new AgglomerativeClustering().train(null, t, { features: { include: ["radius_mean", "texture_mean"] }, protocol: { kind: "none" } }),
  );
}, 300_000);
afterAll(() => SpinoML.close());

/** ECharts numbers each chart instance in the SVG's ids and classes (zr0-…, zr1-…): compare without the numbers. */
const same = (svg: string) => svg.replace(/zr\d+-[A-Za-z]+-?\d*/g, "zr-id");
/** Options hold formatter functions: compare their source text. */
const plain = (o: unknown) => JSON.stringify(o, (_k, v) => (typeof v === "function" ? `fn:${String(v)}` : v));

/** The data and request a data chart is drawn with in this test. */
function dataRequest(kind: string): { data: Dataset; columns: string[]; group_by?: string } {
  const spec = listCharts().find((s) => s.kind === kind)!;
  const c = spec.inputs.columns;
  if (c && !c.numeric && c.min > 0) return { data: cats, columns: ["colour"], ...(spec.inputs.groupBy ? { group_by: "size" } : {}) };
  const numeric = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"];
  const columns = !c || c.min === 0 ? [] : numeric.slice(0, Math.max(c.min, Math.min(c.max, 2)));
  return { data: t, columns, ...(spec.inputs.groupBy ? { group_by: "diagnosis" } : {}) };
}

/** Visualize Data's own drawing of a chart: computeChartAsync, then the SVG with the document. */
async function noCode(kind: string, ctx: ChartContext, req: { columns: string[]; groupBy: string | null }, options: Record<string, unknown> = {}) {
  const r = await computeChartAsync(kind, ctx, { ...req, options: options as never });
  const doc = documentFor(kind, { ...req, options: options as never }, ctx);
  return { r, svg: svgFromDocument(r.option, doc) };
}

describe("every chart kind (52; the 2 of the older Train page are refused)", () => {
  it("data charts: the same values, option and SVG as Visualize Data; the document embedded in the SVG", async () => {
    const kinds = kindsForSource("dataset").map((s) => s.kind);
    expect(kinds.length).toBe(24);
    for (const kind of kinds) {
      const { data, ...req } = dataRequest(kind);
      const c = await Chart.create(kind, { dataset: data }, req);
      const ref = await noCode(kind, { exports: ex, dataset: stateOf(data).ds }, { columns: req.columns, groupBy: req.group_by ?? null });
      expect(JSON.stringify(c.data), kind).toBe(JSON.stringify(ref.r.data));
      expect(plain(c.option), kind).toBe(plain(ref.r.option));
      const svg = c.toSvg();
      expect(same(svg), kind).toBe(same(ref.svg));
      expect(parseChartDocument(chartDocumentFromSvg(svg)!).kind).toBe(kind);
    }
  }, 300_000);

  it("model charts: from a training result, the same as Visualize Data draws for a model trained in the session", async () => {
    const kinds = kindsForSource("run").map((s) => s.kind);
    expect(kinds.length).toBe(28);
    const drawn: string[] = [];
    for (const kind of kinds) {
      for (const r of results) {
        const p = TrainingResult.preparedOf(r);
        const ctx: ChartContext = { exports: ex, run: TrainingResult.resultOf(r), dataset: p.dataset, experiment: { input: p.input, config: p.config } };
        const spec = listCharts().find((s) => s.kind === kind)!;
        const feats = TrainingResult.resultOf(r).featureNames;
        const columns = spec.inputs.columns ? feats.slice(0, spec.inputs.columns.min) : [];
        // The validation curve varies a parameter: the engine's name in No-Code's request, the SDK's name here.
        const vc = kind === "validation_curve" && r.algorithm_id === "ridge";
        let ref;
        try {
          ref = await noCode(kind, ctx, { columns, groupBy: null }, vc ? { param: "alpha" } : {});
        } catch {
          continue; // Not drawable from this model: another one draws it.
        }
        const c = await Chart.create(kind, { result: r }, { columns, ...(vc ? { options: { param: "alpha" } } : {}) });
        expect(plain(c.option), `${kind} (${r.algorithm_id})`).toBe(plain(ref.r.option));
        expect(same(c.toSvg()), kind).toBe(same(ref.svg));
        drawn.push(kind);
        break;
      }
    }
    expect(drawn.sort()).toEqual([...kinds].sort());
  }, 300_000);

  it("listChartKinds: the 52 kinds with what each needs; the older Train page's two are refused", async () => {
    const all = listChartKinds();
    expect(all.length).toBe(52);
    expect(listChartKinds("data").length).toBe(24);
    // Step 0 (Tests Completeness Scan), S1: each kind says its purpose, and the filter keeps that purpose only.
    for (const k of all) expect(["data", "model"], k.kind).toContain(k.purpose);
    expect(listChartKinds("data").every((k) => k.purpose === "data")).toBe(true);
    expect(listChartKinds("model").every((k) => k.purpose === "model")).toBe(true);
    expect(listChartKinds("data").length + listChartKinds("model").length).toBe(all.length);
    const roc = all.find((k) => k.kind === "roc")!;
    expect([roc.sources, roc.needs_truth, roc.can_facet]).toEqual([["result", "outputs"], true, false]);
    expect(all.find((k) => k.kind === "histogram")).toMatchObject({ sources: ["dataset"], can_facet: true, columns: { min: 1, max: 1, numeric: true } });
    expect(all.find((k) => k.kind === "learning_curve")).toMatchObject({ sources: ["result"], refits: true });
    expect(all.find((k) => k.kind === "coefficients")!.needs_fitted_model).toBe(true);
    expect(all.find((k) => k.kind === "correlation_heatmap")!.options).toEqual([{ name: "method", type: "enum", default: "pearson", choices: ["pearson", "spearman", "kendall"] }]);
    for (const k of ["residual_vs_feature", "metric_bars"]) await expect(Chart.create(k, { dataset: t })).rejects.toBeInstanceOf(UnsupportedOperationError);
  });

  it("requests are checked: kind, columns, source, facets, options", async () => {
    await expect(Chart.create("histogrm", { dataset: t })).rejects.toThrow(/did you mean "histogram"/);
    await expect(Chart.create("histogram", { dataset: t })).rejects.toThrow(/needs 1 column/);
    await expect(Chart.create("roc", { dataset: t })).rejects.toThrow(/not drawn from a dataset/);
    await expect(Chart.create("histogram", { result: results[0]! }, { columns: ["radius_mean"] })).rejects.toThrow(/not drawn from a training/);
    await expect(Chart.create("roc", { result: results[0]! }, { facet_by: "diagnosis" })).rejects.toThrow(/cannot be split into facets/);
    await expect(Chart.create("correlation_heatmap", { dataset: t }, { options: { methd: "spearman" } })).rejects.toThrow(/did you mean "method"/);
    await expect(Chart.create("histogram", { dataset: t }, { columns: [999] })).rejects.toThrow(/outside the dataset/);
    await expect(Chart.create("histogram", {})).rejects.toBeInstanceOf(OptionError);
    expect((await Chart.create("histogram", { dataset: t }, { columns: [2] })).document.columns).toEqual([stateOf(t).ds.columns[2]!.meta.name]);
  });

  it("facets: Visualize Data's panels (facetChart)", async () => {
    const c = await Chart.create("histogram", { dataset: t }, { columns: ["radius_mean"], facet_by: "diagnosis" });
    const ref = await facetChart("histogram", { exports: ex, dataset: stateOf(t).ds }, { columns: ["radius_mean"], groupBy: null, options: {} }, "diagnosis");
    expect(plain(c.option)).toBe(plain(ref.option));
    expect(c.data).toBeNull();
    expect(c.document.facet).toEqual({ by: "diagnosis" });
  });
});

describe("files", () => {
  it("svg, png, pdf carry the document; csv is the values; json the document; html a standalone page", async () => {
    const c = await Chart.create("scatter", { dataset: t }, { columns: ["radius_mean", "texture_mean"], title: "Radius and texture" });
    const svg = fs.readFileSync(await c.save(path.join(dir, "s.svg")), "utf8");
    expect(same(svg)).toBe(same(c.toSvg()));
    const png = new Uint8Array(fs.readFileSync(await c.save(path.join(dir, "s.png"), { width_mm: 100, height_mm: 60, scale: 2 })));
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

  it("Dashboard: one file per chart, named as Visualize Data names them", async () => {
    const d = new Dashboard("Tutorial");
    d.add(await Chart.create("histogram", { dataset: t }, { columns: ["radius_mean"] })).add(await Chart.create("roc", { result: results[0]! }, { title: "ROC / logistic" }));
    const files = await d.save(path.join(dir, "dash"), { format: "svg" });
    expect(files.map((f) => path.basename(f))).toEqual(["01_histogram.svg", "02_ROC _ logistic.svg"]);
    expect((await d.save(path.join(dir, "dash-png"))).every((f) => f.endsWith(".png"))).toBe(true);
  });
});

describe("model outputs as a source (Visualize Data › Upload outputs)", () => {
  it("an outputs file draws the model charts it can; the fitted model or the data are asked for when needed", async () => {
    const r = results[0]!;
    const f = await r.saveOutputs(path.join(dir, "lr_outputs.json"));
    const outputs = readArtifact(fs.readFileSync(f, "utf8"), ["training"]).items[0]!.value as ModelOutputsFile;
    const c = await Chart.create("roc", { outputs_file: f });
    const ref = await computeChartAsync("roc", { exports: ex, run: outputsAsRun(outputs, null, ex) }, {});
    expect(plain(c.option)).toBe(plain(ref.option));
    await expect(Chart.create("coefficients", { outputs_file: f })).rejects.toThrow(/reads the fitted model/);
    expect((await Chart.create("coefficients", { outputs_file: f, model: r.model })).kind).toBe("coefficients");
    await expect(Chart.create("learning_curve", { outputs_file: f })).rejects.toThrow(/not drawn from model outputs/);
    // A prediction: its outputs on the predicted rows.
    const p = await r.model.predict(t);
    expect((await Chart.create("confusion", { output: p })).kind).toBe("confusion");
    const noTruth = await Dataset.fromText(fs.readFileSync(path.join(repoRoot, "src/assets/breast-cancer-dataset.csv"), "utf8").split("\n").map((l) => l.split(",").slice(2).join(",")).join("\n"), { name: "x.csv" });
    const q = await r.model.predict(noTruth);
    await expect(Chart.create("roc", { output: q })).rejects.toThrow(/has no target column|have none/);
    await expect(Chart.create("roc", { output: JSON.parse(JSON.stringify(p)) })).rejects.toThrow(/not a copy/);
  });
});
