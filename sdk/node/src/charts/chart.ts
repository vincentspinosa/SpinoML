/**
 * Charts (SDK Implementation §16, §18.9, Step 11): Visualize Data in Node.js. The chart catalogue
 * and its computations are SpinoML's (`computeChartAsync`, `facetChart`, the chart document);
 * ECharts only draws the option (server-side SVG, no browser).
 * - A chart is drawn from a dataset, a training result, a prediction output or a model outputs
 *   file, with the context Visualize Data builds for each (`outputsAsRun` for outputs).
 * - Files: .svg (the document embedded), .png (optional `@resvg/resvg-js`), .pdf (optional
 *   `@resvg/resvg-js` + `jpeg-js`), .csv (the values), .json (the chart document), .html (a
 *   standalone page with the installed ECharts inlined, offline). PNG, SVG and PDF carry the
 *   document, so `Chart.load` draws the chart again from them.
 */
import { isZipBytes } from "../../../../src/project/zip";
import { readSpinomlFile } from "../internal/files";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import type { EChartsOption } from "echarts";
import { canFacetKind, documentFor, kindsForSource, NEEDS_TRUTH, optionCsv, outputsBlockCore, settingsOf, svgFromDocument, type ChartSourceType } from "../../../../src/app-core/charts";
import { predictionOutputs } from "../../../../src/app-core/predict";
import { safeNamePart } from "../../../../src/app-core/names";
import { chartDocumentFromSvg, chartToSvg, DEFAULT_EXPORT, mmToPx } from "../../../../src/charts/export";
import { parseChartDocument, renderChartDocument, serializeChartDocument, type ChartDocument, type ChartExportSettings } from "../../../../src/charts/document";
import { chartPdf, embedPngText, readPdfChart, readPngText } from "../../../../src/charts/export-embed";
import { facetChart } from "../../../../src/charts/facets";
import { NEEDS_FITTED_MODEL, NEEDS_SESSION_TRAINING, outputsAsRun } from "../../../../src/charts/outputs-run";
import { computeChartAsync, getChart, listCharts, type ChartContext, type ChartPurpose } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import { readArtifact, type ModelOutputsFile } from "../../../../src/registry/formats";
import { chartPalette, setPaletteFromCssText } from "../../../../src/styles/palette";
import { Dataset, requireImported } from "../data/dataset";
import { FileError, OptionError, OptionalDependencyError, UnsupportedFormatError, UnsupportedOperationError } from "../internal/errors";
import { algorithmNames, snakeOf } from "../internal/names";
import { closest, validateOptions } from "../internal/options";
import { loadEngine } from "../runtime/engine";
import { readBytes, writeAtomic } from "../runtime/fs";
import { palettePath } from "../runtime/paths";
import { TrainedModel, TrainingResult } from "../models/trained";
import { PredictionRun } from "../models/predict";

let paletteReady = false;
/** The website's chart colours (palette.css), once. */
function ensurePalette(): void {
  if (paletteReady) return;
  const p = palettePath();
  if (!p) throw new FileError("The chart palette (palette.css) is missing from the package.", { path: "assets/palette.css" });
  setPaletteFromCssText(fs.readFileSync(p, "utf8"));
  paletteReady = true;
}

/** What a chart is drawn from (one of them; a dataset may go with a result, output or outputs file). */
export interface ChartContextInput {
  dataset?: Dataset;
  /** A training: model charts, and the charts that refit the model (learning curves…). */
  result?: TrainingResult;
  /** A prediction (predict / predictMany): its outputs on the predicted rows. */
  output?: unknown;
  /** A model outputs file (Train › Download outputs, Predict › Download outputs). */
  outputs_file?: string;
  /** With `outputs_file`: the trained model, for the charts that read the fitted model. */
  model?: TrainedModel;
  /** A prediction run (Predict › Download run, or PredictionRun): one model's outputs on the predicted rows, with that model. */
  prediction_run?: string | PredictionRun;
  /** With `prediction_run`: which model (its label in the run; default the first). */
  model_label?: string;
}

export interface ChartRequestInput {
  /** Column names (or 0-based indexes of the dataset). */
  columns?: ReadonlyArray<string | number>;
  group_by?: string | null;
  /** One panel per level of this column (data charts only). */
  facet_by?: string | null;
  /** The chart's options (SDK names; listChartKinds gives them). */
  options?: Record<string, unknown>;
  title?: string | null;
}

export interface ExportSettings {
  width_mm?: number;
  height_mm?: number;
  font_size?: number;
  /** PNG / PDF pixels per CSS pixel (default 4). */
  scale?: number;
  /** Instead of `scale`: dots per inch (scale = dpi / 96). */
  dpi?: number;
}

interface Built {
  ctx: ChartContext;
  source: ChartSourceType;
  outputs: ModelOutputsFile | null;
  model: unknown;
  warnings: string[];
}

async function contextOf(input: ChartContextInput | undefined, where: string): Promise<Built> {
  const o = input ?? {};
  if (typeof o !== "object") throw new OptionError(`${where}: the context is { dataset, result, output, outputs_file, model }.`, {});
  const bad = Object.keys(o).filter((k) => !["dataset", "result", "output", "outputs_file", "model", "prediction_run", "model_label"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown context key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (keys: dataset, result, output, outputs_file, model, prediction_run, model_label).`, {});
  const models = [o.result, o.output, o.outputs_file, o.prediction_run].filter((x) => x !== undefined && x !== null);
  if (models.length > 1) throw new OptionError(`${where}: give one of result, output, outputs_file and prediction_run.`, {});
  if (o.model_label !== undefined && o.prediction_run === undefined) throw new OptionError(`${where}: "model_label" goes with "prediction_run".`, { option: "model_label" });
  const exports = await loadEngine();
  ensurePalette();
  let ds: CanonicalDataset | undefined;
  if (o.dataset !== undefined) {
    if (!(o.dataset instanceof Dataset)) throw new OptionError(`${where}: "dataset" is a Dataset.`, { option: "dataset" });
    ds = requireImported(o.dataset, "charts").ds;
  }
  const warnings: string[] = [];
  if (o.result !== undefined) {
    if (!(o.result instanceof TrainingResult)) throw new OptionError(`${where}: "result" is a TrainingResult (await model.train(…)).`, { option: "result" });
    const p = TrainingResult.preparedOf(o.result);
    // As a model trained in this session: its run, its data and what it was made from (refits).
    return { ctx: { exports, run: TrainingResult.resultOf(o.result), dataset: ds ?? p.dataset, experiment: { input: p.input, config: p.config } }, source: "run", outputs: null, model: null, warnings };
  }
  let outputs: ModelOutputsFile | null = null;
  let model: unknown = null;
  if (o.output !== undefined) {
    const { outputHidden } = await import("../models/predict");
    const h = outputHidden(o.output);
    if (!h) throw new OptionError(`${where}: "output" is the result of predict / predictMany (not a copy).`, { option: "output" });
    outputs = predictionOutputs(h.file, h.result, h.data);
    model = h.file;
    ds = ds ?? h.data;
  } else if (o.outputs_file !== undefined) {
    if (typeof o.outputs_file !== "string") throw new OptionError(`${where}: "outputs_file" is a path.`, { option: "outputs_file" });
    const { text } = await readSpinomlFile(o.outputs_file, ["spinoml-model-outputs"], where);
    try {
      const items = readArtifact(text, ["training"]).items.filter((i) => i.format === "spinoml-model-outputs");
      if (!items.length) throw new Error("This file holds no model outputs.");
      outputs = items[0]!.value as ModelOutputsFile;
    } catch (err) {
      throw new UnsupportedFormatError(`${where}: "outputs_file": ${(err as Error).message}`, { path: o.outputs_file });
    }
    if (o.model !== undefined) {
      if (!(o.model instanceof TrainedModel)) throw new OptionError(`${where}: "model" is a TrainedModel (Model.load).`, { option: "model" });
      model = TrainedModel.fileOf(o.model);
    }
    // Visualize Data reads the outputs with the dataset they were made on (same rows), when there is one.
    if (ds && ds.fingerprint !== outputs.datasetFingerprint) {
      warnings.push("The dataset is not the one these outputs were made on (another fingerprint): the charts that read the data do not use it.");
      ds = undefined;
    }
  } else if (o.prediction_run !== undefined) {
    // Visualize Data › Upload a prediction run: each model's outputs, with that model.
    const run = o.prediction_run instanceof PredictionRun ? o.prediction_run : typeof o.prediction_run === "string" ? await PredictionRun.load(o.prediction_run) : null;
    if (!run) throw new OptionError(`${where}: "prediction_run" is a path or a PredictionRun.`, { option: "prediction_run" });
    const f = PredictionRun.fileOf(run);
    const labels = f.outputs.map((x) => x.model);
    const i = o.model_label === undefined ? f.outputs.findIndex((x) => x.output) : labels.indexOf(o.model_label);
    if (i < 0) {
      const c = typeof o.model_label === "string" ? closest(o.model_label, labels) : [];
      throw new OptionError(`${where}: the run has no model ${JSON.stringify(o.model_label)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. Its models: ${labels.join(", ")}.`, { option: "model_label", models: labels });
    }
    if (!f.outputs[i]!.output) throw new UnsupportedFormatError(`${where}: the run holds no outputs for “${labels[i]}”.`, {});
    outputs = f.outputs[i]!.output!;
    model = f.models[i] ?? null;
    if (ds && ds.fingerprint !== outputs.datasetFingerprint) {
      warnings.push("The dataset is not the one these outputs were made on (another fingerprint): the charts that read the data do not use it.");
      ds = undefined;
    }
    if (o.model !== undefined) throw new OptionError(`${where}: "model" goes with "outputs_file" (a run carries its models).`, { option: "model" });
  } else if (o.model !== undefined) throw new OptionError(`${where}: "model" goes with "outputs_file".`, { option: "model" });
  if (outputs) return { ctx: { exports, run: outputsAsRun(outputs, model as never, exports), ...(ds ? { dataset: ds } : {}) }, source: "outputs", outputs, model, warnings };
  if (!ds) throw new OptionError(`${where}: give what the chart is drawn from: { dataset }, { result }, { output } or { outputs_file }.`, {});
  return { ctx: { exports, dataset: ds }, source: "dataset", outputs: null, model: null, warnings };
}

function exportSettings(s: ExportSettings | undefined, base: ChartExportSettings, where: string, format: "svg" | "png"): ChartExportSettings {
  const o = s ?? {};
  if (typeof o !== "object") throw new OptionError(`${where}: settings are { width_mm, height_mm, font_size, scale, dpi }.`, {});
  const bad = Object.keys(o).filter((k) => !["width_mm", "height_mm", "font_size", "scale", "dpi"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown setting${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (width_mm, height_mm, font_size, scale, dpi).`, {});
  const pos = (v: unknown, k: string) => {
    if (v === undefined) return undefined;
    if (typeof v !== "number" || !(v > 0 && v < 10000)) throw new OptionError(`${where}: "${k}" is a positive number.`, { option: k });
    return v;
  };
  if (o.scale !== undefined && o.dpi !== undefined) throw new OptionError(`${where}: give "scale" or "dpi", not both.`, {});
  const dpi = pos(o.dpi, "dpi");
  return { ...base, format, widthMm: pos(o.width_mm, "width_mm") ?? base.widthMm, heightMm: pos(o.height_mm, "height_mm") ?? base.heightMm, fontSize: pos(o.font_size, "font_size") ?? base.fontSize, scale: dpi !== undefined ? dpi / 96 : (pos(o.scale, "scale") ?? base.scale) };
}

const requireFrom = createRequire(import.meta.url);
async function optional<T>(name: string, what: string): Promise<T> {
  try {
    return (await import(name)) as T;
  } catch {
    throw new OptionalDependencyError(`${what} needs the optional package ${name}: npm install ${name}`, { package: name });
  }
}

/** The SVG rasterised (white paper, as the website draws it on a canvas). */
async function raster(svg: string, e: ChartExportSettings, what: string): Promise<{ png: Uint8Array; rgba: Uint8Array; w: number; h: number }> {
  const { Resvg } = await optional<{ Resvg: new (svg: string, o: unknown) => { render(): { asPng(): Uint8Array; pixels: Uint8Array; width: number; height: number } } }>("@resvg/resvg-js", what);
  const w = Math.round(mmToPx(e.widthMm) * e.scale);
  const r = new Resvg(svg, { fitTo: { mode: "width", value: w }, background: chartPalette().white, font: { loadSystemFonts: true } }).render();
  return { png: new Uint8Array(r.asPng()), rgba: new Uint8Array(r.pixels), w: r.width, h: r.height };
}

/** One chart: its kind, data (the computed values), ECharts option and chart document. */
export class Chart {
  readonly kind: string;
  readonly label: string;
  /** The computed values the chart draws (null for a faceted chart: see `panels`). */
  readonly data: unknown;
  /** The ECharts option (plain JSON): draw it with your own ECharts if you like. */
  readonly option: EChartsOption;
  /** The chart document (`spinoml-chart`): what the chart is, to draw it again. */
  readonly document: ChartDocument;
  readonly warnings: string[];

  private constructor(kind: string, data: unknown, option: EChartsOption, doc: ChartDocument, warnings: string[]) {
    this.kind = kind;
    this.label = getChart(kind).label;
    this.data = data;
    this.option = option;
    this.document = doc;
    this.warnings = warnings;
  }

  /** Draw a chart as Visualize Data does (`listChartKinds()` gives the kinds and what each needs). */
  static async create(kind: string, ctx: ChartContextInput, request: ChartRequestInput = {}): Promise<Chart> {
    const where = `Chart.create("${kind}")`;
    const kinds = listCharts().map((s) => s.kind);
    if (typeof kind !== "string" || !kinds.includes(kind)) {
      const c = typeof kind === "string" ? closest(kind, kinds) : [];
      throw new OptionError(`Chart.create: unknown chart ${JSON.stringify(kind)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. listChartKinds() gives them.`, { kind, suggestions: c });
    }
    const spec = getChart(kind);
    const r = request ?? {};
    const badR = Object.keys(r).filter((k) => !["columns", "group_by", "facet_by", "options", "title"].includes(k));
    if (badR.length) throw new OptionError(`${where}: unknown request key${badR.length > 1 ? "s" : ""} ${badR.map((k) => `"${k}"`).join(", ")} (columns, group_by, facet_by, options, title).`, {});
    if (spec.inputs.needs.includes("session")) throw new UnsupportedOperationError(`${where}: ${spec.label} belongs to the older Train page and is no longer offered by Visualize Data.`, { kind });
    const b = await contextOf(ctx, where);
    if (!kindsForSource(b.source).some((s) => s.kind === kind)) {
      const what = b.source === "dataset" ? "a dataset (give a training result or outputs)" : b.source === "outputs" ? "model outputs (give the training result)" : "a training";
      throw new UnsupportedOperationError(`${where}: ${spec.label} is not drawn from ${what}.`, { kind, source: b.source });
    }
    if (b.outputs) {
      const why = outputsBlockCore(kind, b.outputs, b.model);
      if (why) throw new UnsupportedOperationError(`${where}: ${why}`, { kind });
      if (spec.inputs.needs.includes("dataset") && !b.ctx.dataset) throw new UnsupportedOperationError(`${where}: This chart also reads the data the model was evaluated on: give it as "dataset" (the same rows).`, { kind });
    }
    const names = b.ctx.dataset?.columns.map((c) => c.meta.name) ?? null;
    const col = (ref: unknown, what: string): string => {
      if (typeof ref === "number") {
        if (!names) throw new OptionError(`${where}: ${what} ${ref} is an index, and the chart has no dataset: give the column name.`, {});
        if (!Number.isInteger(ref) || ref < 0 || ref >= names.length) throw new OptionError(`${where}: ${what} index ${ref} is outside the dataset (0 to ${names.length - 1}).`, {});
        return names[ref]!;
      }
      if (typeof ref !== "string" || !ref) throw new OptionError(`${where}: ${what} is a column name or a 0-based index.`, {});
      return ref;
    };
    if (r.columns !== undefined && !Array.isArray(r.columns)) throw new OptionError(`${where}: "columns" is a list of columns.`, {});
    const columns = (r.columns ?? []).map((c) => col(c, "a column"));
    const groupBy = r.group_by === undefined || r.group_by === null ? null : col(r.group_by, '"group_by"');
    if (groupBy && !spec.inputs.groupBy) throw new OptionError(`${where}: ${spec.label} has no grouping ("group_by").`, {});
    const facetBy = r.facet_by === undefined || r.facet_by === null ? null : col(r.facet_by, '"facet_by"');
    if (facetBy && !canFacetKind(kind, b.source)) throw new OptionError(`${where}: ${spec.label} cannot be split into facets (facets split a dataset; not for model charts nor charts that refit the model).`, {});
    const options = validateOptions(spec.options, r.options ?? {}, `${where} options`);
    // A chart option that names a model parameter (validation curve): the SDK name → the engine's.
    if (typeof options.param === "string" && options.param && b.ctx.run && spec.options.some((x) => x.name === "param")) {
      try {
        options.param = algorithmNames(b.ctx.run.algorithmId).toEngine[options.param] ?? options.param;
      } catch {
        /* not a known algorithm: the engine names it */
      }
    }
    const req = { columns, groupBy, options };
    let data: unknown;
    let option: EChartsOption;
    const warnings = [...b.warnings];
    try {
      if (facetBy) {
        const f = await facetChart(kind, b.ctx, req, facetBy);
        data = null;
        option = f.option;
        if (f.dropped.length) warnings.push(`${f.dropped.length} group(s) not drawn (at most 12 panels): ${f.dropped.slice(0, 5).join(", ")}${f.dropped.length > 5 ? "…" : ""}.`);
      } else {
        const c = await computeChartAsync(kind, b.ctx, req);
        data = c.data;
        option = c.option;
      }
    } catch (err) {
      if (err instanceof Error && !(err as { code?: unknown }).code) throw new OptionError(`${where}: ${err.message}`, {});
      throw err;
    }
    const doc = documentFor(kind, { columns, groupBy, options, facetBy, title: r.title ?? null, export: { ...DEFAULT_EXPORT } }, b.ctx);
    if (r.title) option = { ...option, title: { ...((Array.isArray(option.title) ? option.title[0] : option.title) ?? {}), text: r.title } };
    return new Chart(kind, data, option, doc, warnings);
  }

  /** A chart file SpinoML wrote (.json, or .svg / .png / .pdf with the document embedded), drawn again on `ctx`. */
  static async load(file: string, ctx: ChartContextInput): Promise<Chart> {
    const where = "Chart.load";
    if (typeof file !== "string" || !file) throw new FileError(`${where}: give the path of a chart file.`, { path: String(file) });
    const bytes = await readBytes(path.resolve(file));
    const ext = path.extname(file).toLowerCase();
    let text: string | null;
    if (isZipBytes(bytes)) text = (await readSpinomlFile(file, ["spinoml-chart"], where)).text;
    else if (ext === ".png") text = readPngText(bytes);
    else if (ext === ".pdf") text = readPdfChart(bytes);
    else if (ext === ".svg") text = chartDocumentFromSvg(new TextDecoder().decode(bytes));
    else text = new TextDecoder().decode(bytes);
    if (!text) throw new UnsupportedFormatError(`${where}: ${path.basename(file)} carries no SpinoML chart document.`, { path: file });
    let doc: ChartDocument;
    try {
      doc = parseChartDocument(text);
    } catch (err) {
      throw new UnsupportedFormatError(`${where}: ${(err as Error).message}`, { path: file });
    }
    const b = await contextOf(ctx, where);
    const r = await renderChartDocument(doc, b.ctx);
    return new Chart(doc.kind, r.data, r.option, doc, [...b.warnings, ...r.warnings]);
  }

  /** The SVG (ECharts' server-side renderer, publication style), with the chart document embedded. */
  toSvg(settings?: ExportSettings): string {
    ensurePalette();
    const e = exportSettings(settings, settingsOf(this.document), "toSvg", "svg");
    return chartToSvg(this.option, e, { ...this.document, export: e });
  }

  /** Write the chart: .svg, .png, .pdf (the document embedded), .csv (values), .json (document) or .html (standalone page). */
  async save(file: string, settings?: ExportSettings): Promise<string> {
    if (typeof file !== "string" || !file.trim()) throw new FileError("The output path is empty.", { path: String(file) });
    const p = path.resolve(file);
    const ext = path.extname(p).toLowerCase();
    if (![".svg", ".png", ".pdf", ".csv", ".json", ".html"].includes(ext)) throw new OptionError(`save: the file name ends with .svg, .png, .pdf, .csv, .json or .html (got ${JSON.stringify(path.basename(p))}).`, { path: p });
    ensurePalette();
    const e = exportSettings(settings, settingsOf(this.document), "save", ext === ".png" ? "png" : "svg");
    const doc: ChartDocument = { ...this.document, export: e };
    await writeAtomic(p, await this.#bytes(ext, doc, e));
    return p;
  }

  async #bytes(ext: string, doc: ChartDocument, e: ChartExportSettings): Promise<Uint8Array | string> {
    if (ext === ".svg") return svgFromDocument(this.option, doc);
    if (ext === ".csv") return optionCsv(this.option);
    if (ext === ".json") return serializeChartDocument(doc);
    if (ext === ".html") return htmlPage(this.option, doc);
    const svg = chartToSvg(this.option, e, doc);
    if (ext === ".png") {
      const r = await raster(svg, e, "PNG export");
      return embedPngText(r.png, serializeChartDocument(doc));
    }
    const jpeg = await optional<{ encode(img: { data: Uint8Array; width: number; height: number }, quality: number): { data: Uint8Array } }>("jpeg-js", "PDF export");
    const r = await raster(svg, e, "PDF export");
    const j = (jpeg as unknown as { default?: typeof jpeg }).default ?? jpeg;
    const enc = j.encode({ data: r.rgba, width: r.w, height: r.h }, 95);
    return chartPdf(new Uint8Array(enc.data), r.w, r.h, e.widthMm, e.heightMm, serializeChartDocument(doc));
  }
}

/** A standalone page: the option and the installed ECharts, inlined (works offline). */
function htmlPage(option: EChartsOption, doc: ChartDocument): string {
  let lib: string;
  try {
    lib = fs.readFileSync(requireFrom.resolve("echarts/dist/echarts.min.js"), "utf8");
  } catch {
    throw new FileError("The echarts package is missing (npm install echarts).", { path: "echarts/dist/echarts.min.js" });
  }
  const e = settingsOf(doc);
  const json = (v: unknown) => JSON.stringify(v).replace(/</g, "\\u003c");
  const title = (doc.title ?? getChart(doc.kind).label).replace(/[<&]/g, (c) => (c === "<" ? "&lt;" : "&amp;"));
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${title}</title>
<script type="application/json" id="spinoml-chart">${json(doc)}</script>
<script>${lib.replace(/<\/script/gi, "<\\/script")}</script>
</head>
<body style="margin:0;background:${chartPalette().white}">
<div id="chart" style="width:${mmToPx(e.widthMm) * 2}px;height:${mmToPx(e.heightMm) * 2}px"></div>
<script>echarts.init(document.getElementById("chart")).setOption(${json(option)});</script>
</body>
</html>
`;
}

/** Several charts, saved together as Visualize Data downloads a dashboard (`NN_<title or kind>.<format>`). */
export class Dashboard {
  readonly name: string;
  readonly charts: Chart[] = [];

  constructor(name = "dashboard") {
    if (typeof name !== "string" || !name) throw new OptionError("Dashboard: the name is a non-empty text.", {});
    this.name = name;
  }

  add(chart: Chart): this {
    if (!(chart instanceof Chart)) throw new OptionError("Dashboard.add: give a Chart (Chart.create).", {});
    this.charts.push(chart);
    return this;
  }

  /** Every chart as one image file each, in `directory` (made when missing). */
  async save(directory: string, options: { format?: "png" | "svg" | "pdf"; settings?: ExportSettings } = {}): Promise<string[]> {
    const format = options.format ?? "png";
    if (!["png", "svg", "pdf"].includes(format)) throw new OptionError('Dashboard.save: "format" is "png", "svg" or "pdf".', { option: "format" });
    if (!this.charts.length) return [];
    const dir = path.resolve(directory);
    fs.mkdirSync(dir, { recursive: true });
    const out: string[] = [];
    for (const [i, c] of this.charts.entries()) {
      const base = `${String(i + 1).padStart(2, "0")}_${safeNamePart(c.document.title || c.kind) || "chart"}`;
      out.push(await c.save(path.join(dir, `${base}.${format}`), options.settings));
    }
    return out;
  }
}

export interface ChartKindInfo {
  kind: string;
  label: string;
  purpose: ChartPurpose;
  doc: string;
  /** What it is drawn from: "dataset", "result" (a training), "outputs" (a prediction or an outputs file). */
  sources: Array<"dataset" | "result" | "outputs">;
  /** Columns it takes (null: none). */
  columns: { min: number; max: number; numeric: boolean } | null;
  group_by: boolean;
  can_facet: boolean;
  /** It compares predictions with the true values (outputs need them). */
  needs_truth: boolean;
  /** From outputs it also needs the fitted model (`model`). */
  needs_fitted_model: boolean;
  /** It refits the model (slow): from a training result only. */
  refits: boolean;
  options: Array<{ name: string; type: string; default: unknown; choices: unknown[] | null }>;
}

/** Visualize Data's charts (the two of the older Train page excepted), with what each needs. */
export function listChartKinds(purpose?: "data" | "model"): ChartKindInfo[] {
  if (purpose !== undefined && purpose !== "data" && purpose !== "model") throw new OptionError('listChartKinds: purpose is "data" or "model".', {});
  const inSource = (t: ChartSourceType) => new Set(kindsForSource(t).map((s) => s.kind));
  const ds = inSource("dataset");
  const run = inSource("run");
  const out = inSource("outputs");
  return listCharts(purpose)
    .filter((s) => ds.has(s.kind) || run.has(s.kind))
    .map((s) => ({
      kind: s.kind,
      label: s.label,
      purpose: s.purpose,
      doc: s.doc,
      sources: [...(ds.has(s.kind) ? (["dataset"] as const) : []), ...(run.has(s.kind) ? (["result"] as const) : []), ...(out.has(s.kind) ? (["outputs"] as const) : [])],
      columns: s.inputs.columns ? { ...s.inputs.columns } : null,
      group_by: !!s.inputs.groupBy,
      can_facet: canFacetKind(s.kind, "dataset") && ds.has(s.kind),
      needs_truth: NEEDS_TRUTH.has(s.kind),
      needs_fitted_model: NEEDS_FITTED_MODEL.has(s.kind),
      refits: !!s.refits,
      options: s.options.map((o) => ({ name: snakeOf(o.name), type: o.type, default: typeof o.default === "bigint" ? o.default.toString() : o.default, choices: o.choices ? [...o.choices] : null })),
    }));
}

export { NEEDS_SESSION_TRAINING };
