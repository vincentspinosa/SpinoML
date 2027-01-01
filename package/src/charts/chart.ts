/**
 * Charts: drawn in Node.js. The chart catalogue
 * and its computations are SpinoML's (`computeChartAsync`, the chart document);
 * ECharts only draws the option (server-side SVG, no browser).
 * - A chart is drawn from a dataset, a training result, a prediction output or a model outputs
 *   file, with the context each needs (`outputsAsRun` for outputs).
 * - Files: .svg (the document embedded), .png (optional `@resvg/resvg-js`), .pdf (optional
 *   `@resvg/resvg-js` + `jpeg-js`), .csv (the values), .json (the chart document), .html (a
 *   standalone page with the installed ECharts inlined, offline). PNG, SVG and PDF carry the
 *   document, so `Chart.load` draws the chart again from them.
 */
import { isZipBytes } from "../../../src/project/zip";
import { checkSignal, throwIfAborted } from "../internal/abort";
import { JSON_FORMAT_VERSION, plainJson } from "../internal/json";
import { readSpinomlFile, readSpinomlValue } from "../internal/files";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import type { EChartsOption } from "echarts";
import { documentFor, kindsForSource, NEEDS_TRUTH, optionCsv, outputsBlockCore, settingsOf, svgFromDocument, type ChartSourceType } from "../../../src/workflow/charts";
import { predictionOutputs } from "../../../src/workflow/predict";
import { chartDocumentFromSvg, chartToSvg, DEFAULT_EXPORT, mmToPx } from "../../../src/charts/export";
import { parseChartDocument, renderChartDocument, serializeChartDocument, type ChartDocument, type ChartExportSettings } from "../../../src/charts/document";
import { chartPdf, embedPngText, readPdfChart, readPngText } from "../../../src/charts/export-embed";
import { webOption } from "../../../src/charts/web-option";
import { NEEDS_FITTED_MODEL, NEEDS_TRAINING, outputsAsRun } from "../../../src/charts/outputs-run";
import { computeChartAsync, getChart, listCharts, type ChartContext } from "../../../src/charts/registry";
import "../../../src/charts/specs";
import type { CanonicalDataset } from "../../../src/dataset/types";
import { readArtifact, type ModelOutputsFile } from "../../../src/registry/formats";
import { chartPalette, setPaletteFromCssText } from "../../../src/styles/palette";
import { Dataset, importedFrom, requireImported } from "../data/dataset";
import { FileError, OptionError, OptionalDependencyError, UnsupportedFormatError, UnsupportedOperationError } from "../internal/errors";
import { closest, unknownNames, validateOptions } from "../internal/options";
import { loadEngine } from "../runtime/engine";
import { readBytes, writeAtomic } from "../runtime/fs";
import { paletteCss } from "../embedded/palette";
import { loadEcharts } from "../embedded/echarts";
import { TrainedModel, TrainingResult } from "../models/trained";
import { PredictionRun } from "../models/predict";

let paletteReady = false;
/** The chart colours (palette.css), once. */
function ensurePalette(): void {
  if (paletteReady) return;
  setPaletteFromCssText(paletteCss());
  paletteReady = true;
}

/** What a chart is drawn from (one of them; a dataset may go with a result, output or outputs file). */
export interface ChartContextInput {
  dataset?: Dataset;
  /** A training: model charts, and the charts that refit the model (learning curves…). */
  result?: TrainingResult;
  /** A prediction (predict / predictMany): its outputs on the predicted rows. */
  output?: unknown;
  /** A model outputs file (`saveOutputs`). */
  outputsFile?: string | object;
  /** With `outputsFile`: the trained model, for the charts that read the fitted model. */
  model?: TrainedModel;
  /** A prediction run (`PredictionRun`): one model's outputs on the predicted rows, with that model. */
  predictionRun?: string | PredictionRun;
  /** With `predictionRun`: which model (its label in the run; default the first). */
  modelLabel?: string;
}

export interface ChartRequestInput {
  /** Column names (or 0-based indexes of the dataset). */
  columns?: ReadonlyArray<string | number>;
  groupBy?: string | null;
  /** The chart's options (listChartKinds gives them). */
  options?: Record<string, unknown>;
  title?: string | null;
  /** Stops the work between two steps; `Chart.create` then throws CancelledError. */
  signal?: AbortSignal;
}

export interface ExportSettings {
  widthMm?: number;
  heightMm?: number;
  fontSize?: number;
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

const CONTEXT_KEYS: readonly string[] = ["dataset", "result", "output", "outputsFile", "model", "predictionRun", "modelLabel"];
/** ECharts cannot make an axis for values that are all below 1e-18 (and not all 0). */
function tooSmall(option: EChartsOption): boolean {
  const largest: number[] = [];
  for (const series of [option.series ?? []].flat() as Array<{ data?: unknown[] }>)
    for (const d of series.data ?? []) {
      const v = d && typeof d === "object" && "value" in d ? (d as { value: unknown }).value : d;
      (Array.isArray(v) ? v : [v]).forEach((x, k) => {
        if (typeof x === "number" && Number.isFinite(x)) largest[k] = Math.max(largest[k] ?? 0, Math.abs(x));
      });
    }
  return largest.some((x) => x > 0 && x < 1e-18);
}

/** The default size of a chart's file: higher when it has many bars, or two plots one above the other. */
function fileSize(kind: string, option: EChartsOption): ChartExportSettings {
  const [axis, series] = [([option.yAxis].flat()[0] as { data?: unknown[] } | undefined)?.data?.length ?? 0, [option.series ?? []].flat().length];
  const heightMm = kind === "metric_bars" ? 28 + axis * series * 3.6 : kind === "reliability" ? 95 : 0;
  return { ...DEFAULT_EXPORT, heightMm: Math.max(DEFAULT_EXPORT.heightMm, Math.round(heightMm)) };
}

/** Other names of the charts: the ones of scikit-learn, pandas and seaborn. Said in the message when a name is not known. */
const USUAL_NAMES: Record<string, string> = {
  scatter: "scatter_trend", scatterplot: "scatter_trend", regplot: "scatter_trend",
  box: "box_grouped", boxplot: "box_grouped", box_plot: "box_grouped",
  bar: "categorical_bars", bars: "categorical_bars", barplot: "categorical_bars", countplot: "categorical_bars", stacked_bars: "grouped_bars",
  hist: "histogram", histplot: "histogram", lineplot: "line", missing: "missing_bars",
  heatmap: "correlation_heatmap", correlation: "correlation_heatmap", correlation_matrix: "correlation_heatmap",
  confusion_matrix: "confusion", roc_curve: "roc", precision_recall: "pr", precision_recall_curve: "pr", pr_curve: "pr",
  calibration: "reliability", calibration_curve: "reliability", feature_importance: "importances", feature_importances: "importances", permutation_importance: "importances",
  partial_dependence: "pdp_ice", pdp: "pdp_ice", ice: "pdp_ice", residuals: "residuals_vs_fitted", residual_plot: "residuals_vs_fitted", predicted_vs_actual: "pred_vs_actual",
  loss: "loss_curve", clusters: "cluster_scatter", metrics: "metric_bars",
};

const REQUEST_KEYS: readonly string[] = ["columns", "groupBy", "options", "title", "signal"];

/** The points of a model are found by the numbers of their rows: the dataset given holds the same rows (`read`: those that the model read). */
function sameRows(given: Dataset, read: readonly CanonicalDataset[], what: string, where: string, warnings: string[]): void {
  const own = [given, importedFrom(given)].map((d) => requireImported(d, "charts").ds);
  if (own.some((a) => read.some((b) => a.fingerprint === b.fingerprint))) return;
  const [n, rows] = [own[0]!.rowIds.length, read.map((b) => b.rowIds.length)];
  if (!rows.includes(n)) throw new OptionError(`${where}: "dataset" has ${n} rows, and ${what} ${rows[0]}: give the same rows, or leave it out.`, { option: "dataset" });
  warnings.push(`The dataset is not the one of ${what}: its rows are taken in the same order.`);
}

async function contextOf(input: ChartContextInput | undefined, where: string, kind: string): Promise<Built> {
  const o = input ?? {};
  if (typeof o !== "object") throw new OptionError(`${where}: the context is { dataset, result, output, outputsFile, model }.`, {});
  const named = o instanceof Dataset ? "dataset" : o instanceof TrainingResult ? "result" : o instanceof PredictionRun ? "predictionRun" : o instanceof TrainedModel ? "model" : null;
  if (named) throw new OptionError(`${where}: say what you give: { ${named}: … }.`, { option: named });
  const bad = Object.keys(o).filter((k) => !CONTEXT_KEYS.includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown context key${bad.length > 1 ? "s" : ""} ${unknownNames(bad, CONTEXT_KEYS)} (keys: ${CONTEXT_KEYS.join(", ")}).`, {});
  const models = [o.result, o.output, o.outputsFile, o.predictionRun].filter((x) => x !== undefined && x !== null);
  if (models.length > 1) throw new OptionError(`${where}: give one of result, output, outputsFile and predictionRun.`, {});
  if (o.modelLabel !== undefined && o.predictionRun === undefined) throw new OptionError(`${where}: "modelLabel" goes with "predictionRun".`, { option: "modelLabel" });
  const [exports] = await Promise.all([loadEngine(), loadEcharts()]);
  ensurePalette();
  let ds: CanonicalDataset | undefined;
  if (o.dataset !== undefined) {
    if (!(o.dataset instanceof Dataset)) throw new OptionError(`${where}: "dataset" is a Dataset.`, { option: "dataset" });
    ds = requireImported(o.dataset, "charts").ds;
  }
  const warnings: string[] = [];
  // The charts that read the model and the data together.
  const both = ["run", "dataset"].every((x) => (getChart(kind).inputs.needs as readonly string[]).includes(x));
  if (o.result !== undefined) {
    if (!(o.result instanceof TrainingResult)) throw new OptionError(`${where}: "result" is a TrainingResult (await model.train(…)).`, { option: "result" });
    const p = TrainingResult.preparedOf(o.result);
    let run = TrainingResult.resultOf(o.result);
    if (ds && both) {
      if (kind === "pdp_ice") run = (await import("../models/predict")).runOnData(run, o.result.model, o.dataset!, where, warnings);
      else sameRows(o.dataset!, [p.train.ds, ...(p.train.parent ? [requireImported(importedFrom(p.train.parent), "charts").ds] : [])], "the training", where, warnings);
    }
    // A training of this program: its run, its data and what it was made from (refits).
    return { ctx: { exports, run, dataset: ds ?? p.dataset, experiment: { input: p.input, config: p.config } }, source: "run", outputs: null, model: null, warnings };
  }
  let outputs: ModelOutputsFile | null = null;
  let model: unknown = null;
  if (o.output !== undefined) {
    const { outputHidden } = await import("../models/predict");
    const h = outputHidden(o.output);
    if (!h) throw new OptionError(`${where}: "output" is the result of predict / predictMany (not a copy).`, { option: "output" });
    outputs = predictionOutputs(h.file, h.result, h.data);
    model = h.file;
    if (ds && both) sameRows(o.dataset!, [h.data], "the prediction", where, warnings);
    ds = ds ?? h.data;
  } else if (o.outputsFile !== undefined) {
    if (!o.outputsFile || (typeof o.outputsFile !== "string" && typeof o.outputsFile !== "object")) throw new OptionError(`${where}: "outputsFile" is a path, or the file's object or bytes.`, { option: "outputsFile" });
    const { text } = await (typeof o.outputsFile === "string" ? readSpinomlFile : readSpinomlValue)(o.outputsFile as string, ["spinoml-model-outputs"], where);
    try {
      const items = readArtifact(text, ["training"]).items.filter((i) => i.format === "spinoml-model-outputs");
      if (!items.length) throw new Error("This file holds no model outputs.");
      outputs = items[0]!.value as ModelOutputsFile;
    } catch (err) {
      throw new UnsupportedFormatError(`${where}: "outputsFile": ${(err as Error).message}`, {});
    }
    if (o.model !== undefined) {
      if (!(o.model instanceof TrainedModel)) throw new OptionError(`${where}: "model" is a TrainedModel (Model.load).`, { option: "model" });
      model = TrainedModel.fileOf(o.model);
    }
    // The outputs are read with the dataset they were made on (same rows), when there is one.
    if (ds && ds.fingerprint !== outputs.datasetFingerprint) {
      warnings.push("The dataset is not the one these outputs were made on (another fingerprint): the charts that read the data do not use it.");
      ds = undefined;
    }
  } else if (o.predictionRun !== undefined) {
    // A prediction run: each model's outputs, with that model.
    const run = o.predictionRun instanceof PredictionRun ? o.predictionRun : typeof o.predictionRun === "string" ? await PredictionRun.load(o.predictionRun) : null;
    if (!run) throw new OptionError(`${where}: "predictionRun" is a path or a PredictionRun.`, { option: "predictionRun" });
    const f = PredictionRun.fileOf(run);
    const labels = f.outputs.map((x) => x.model);
    const i = o.modelLabel === undefined ? f.outputs.findIndex((x) => x.output) : labels.indexOf(o.modelLabel);
    if (i < 0) {
      const c = typeof o.modelLabel === "string" ? closest(o.modelLabel, labels) : [];
      throw new OptionError(`${where}: the run has no model ${JSON.stringify(o.modelLabel)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. Its models: ${labels.join(", ")}.`, { option: "modelLabel", models: labels });
    }
    if (!f.outputs[i]!.output) throw new UnsupportedFormatError(`${where}: the run holds no outputs for “${labels[i]}”.`, {});
    if (o.modelLabel === undefined && labels.length > 1) warnings.push(`The run holds ${labels.length} models: this chart is the one of “${labels[i]}”. For another, give modelLabel: ${labels.filter((_, k) => k !== i).map((l) => JSON.stringify(l)).join(" or ")}.`);
    outputs = f.outputs[i]!.output!;
    model = f.models[i] ?? null;
    if (ds && ds.fingerprint !== outputs.datasetFingerprint) {
      warnings.push("The dataset is not the one these outputs were made on (another fingerprint): the charts that read the data do not use it.");
      ds = undefined;
    }
    if (o.model !== undefined) throw new OptionError(`${where}: "model" goes with "outputsFile" (a run carries its models).`, { option: "model" });
  } else if (o.model !== undefined) throw new OptionError(`${where}: "model" goes with "outputsFile".`, { option: "model" });
  if (outputs) return { ctx: { exports, run: outputsAsRun(outputs, model as never, exports), ...(ds ? { dataset: ds } : {}) }, source: "outputs", outputs, model, warnings };
  if (!ds) throw new OptionError(`${where}: give what the chart is drawn from: { dataset }, { result }, { output } or { outputsFile }.`, {});
  return { ctx: { exports, dataset: ds }, source: "dataset", outputs: null, model: null, warnings };
}

function exportSettings(s: ExportSettings | undefined, base: ChartExportSettings, where: string, format: "svg" | "png"): ChartExportSettings {
  const o = s ?? {};
  if (typeof o !== "object") throw new OptionError(`${where}: settings are { widthMm, heightMm, fontSize, scale, dpi }.`, {});
  const bad = Object.keys(o).filter((k) => !["widthMm", "heightMm", "fontSize", "scale", "dpi"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown setting${bad.length > 1 ? "s" : ""} ${unknownNames(bad, ["widthMm", "heightMm", "fontSize", "scale", "dpi"])} (widthMm, heightMm, fontSize, scale, dpi).`, {});
  const pos = (v: unknown, k: string) => {
    if (v === undefined) return undefined;
    if (typeof v !== "number" || !(v > 0 && v < 10000)) throw new OptionError(`${where}: "${k}" is a positive number.`, { option: k });
    return v;
  };
  if (o.scale !== undefined && o.dpi !== undefined) throw new OptionError(`${where}: give "scale" or "dpi", not both.`, {});
  const dpi = pos(o.dpi, "dpi");
  return { ...base, format, widthMm: pos(o.widthMm, "widthMm") ?? base.widthMm, heightMm: pos(o.heightMm, "heightMm") ?? base.heightMm, fontSize: pos(o.fontSize, "fontSize") ?? base.fontSize, scale: dpi !== undefined ? dpi / 96 : (pos(o.scale, "scale") ?? base.scale) };
}

async function optional<T>(name: string, what: string): Promise<T> {
  try {
    return (await import(/* webpackIgnore: true */ name)) as T;
  } catch {
    throw new OptionalDependencyError(`${what} needs the optional package ${name}: npm install ${name}`, { package: name });
  }
}

/** The SVG rasterised (white paper). */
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
  /** The computed values the chart draws. */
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

  /** Draw a chart (`listChartKinds()` gives the kinds and what each needs). */
  static async create(kind: string, ctx: ChartContextInput, request: ChartRequestInput = {}): Promise<Chart> {
    const where = `Chart.create("${kind}")`;
    const kinds = listCharts().map((s) => s.kind);
    if (typeof kind !== "string") throw new OptionError('Chart.create: the name of the chart comes first, then what to draw: Chart.create("loss_curve", { result }). listChartKinds() gives the names.', {});
    if (!kinds.includes(kind)) {
      const usual = USUAL_NAMES[kind.trim().toLowerCase().replace(/[\s-]+/g, "_")];
      const c = usual ? [usual] : closest(kind, kinds);
      throw new OptionError(`Chart.create: unknown chart "${kind}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. listChartKinds() gives them.`, { kind, suggestions: c });
    }
    const spec = getChart(kind);
    const r = request ?? {};
    const badR = Object.keys(r).filter((k) => !REQUEST_KEYS.includes(k));
    if (badR.length) throw new OptionError(`${where}: unknown request key${badR.length > 1 ? "s" : ""} ${unknownNames(badR, REQUEST_KEYS)} (keys: ${REQUEST_KEYS.join(", ")}).`, {});
    const signal = checkSignal(r.signal, where);
    throwIfAborted(signal);
    const b = await contextOf(ctx, where, kind);
    throwIfAborted(signal);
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
    const groupBy = r.groupBy === undefined || r.groupBy === null ? null : col(r.groupBy, '"groupBy"');
    if (groupBy && !spec.inputs.groupBy) throw new OptionError(`${where}: ${spec.label} has no grouping ("groupBy").`, {});
    const options = validateOptions(spec.options, r.options ?? {}, `${where} options`);
    const req = { columns, groupBy, options };
    let data: unknown;
    let option: EChartsOption;
    let size = DEFAULT_EXPORT;
    const warnings = [...b.warnings];
    try {
      const c = await computeChartAsync(kind, b.ctx, req);
      data = c.data;
      option = c.option;
      warnings.push(...(spec.warnings?.(data) ?? []));
      if (tooSmall(option)) throw new Error("the values are too close to 0 to be drawn (below 1e-18): multiply the column first, for example with a formula.");
      size = fileSize(kind, option);
    } catch (err) {
      if (err instanceof Error && !(err as { code?: unknown }).code) throw new OptionError(`${where}: ${err.message}`, {});
      throw err;
    }
    throwIfAborted(signal);
    const doc = documentFor(kind, { columns, groupBy, options, title: r.title ?? null, export: size }, b.ctx);
    if (r.title) {
      const title = Array.isArray(option.title) ? option.title[0] : option.title;
      option = { ...option, title: { ...title, text: r.title } };
    }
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
    const b = await contextOf(ctx, where, doc.kind);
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
    if (!FORMATS.includes(ext.slice(1) as ChartFormat)) throw new OptionError(`save: the file name ends with .svg, .png, .pdf, .csv, .json or .html (got ${JSON.stringify(path.basename(p))}).`, { path: p });
    await writeAtomic(p, await this.toBuffer(ext.slice(1) as ChartFormat, settings));
    return p;
  }

  /** The chart as the bytes of a file: what `save` writes for that extension. */
  async toBuffer(format: ChartFormat, settings?: ExportSettings): Promise<Uint8Array> {
    if (!FORMATS.includes(format)) throw new OptionError(`toBuffer: the format is ${FORMATS.map((f) => `"${f}"`).join(", ")}.`, { option: "format" });
    ensurePalette();
    const e = exportSettings(settings, settingsOf(this.document), "save", format === "png" ? "png" : "svg");
    const out = await this.#bytes(`.${format}`, { ...this.document, export: e }, e);
    return typeof out === "string" ? new TextEncoder().encode(out) : out;
  }

  /**
   * The chart's values, and the ECharts option to draw it in a page: `echarts.init(element).setOption(chart.option)`.
   * `size`: the size of that element in pixels (640 × 420 if not given): names, legend and shapes are placed for it.
   */
  toJSON(size?: { width?: number; height?: number }): ChartJson {
    // JSON.stringify calls toJSON with the name of a property.
    const given = size && typeof size === "object" ? size : {};
    const side = (k: "width" | "height", usual: number) => {
      const v = given[k];
      if (v === undefined) return usual;
      if (typeof v !== "number" || !(v >= 100 && v < 10000)) throw new OptionError(`toJSON: "${k}" is a number of pixels, from 100 to 10000.`, { option: k });
      return v;
    };
    const px = { width: side("width", 640), height: side("height", 420) };
    return plainJson<ChartJson>({ formatVersion: JSON_FORMAT_VERSION, kind: this.kind, label: this.label, data: this.data, option: webOption(this.option, px), warnings: this.warnings });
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
    lib = fs.readFileSync(createRequire(import.meta.url ?? path.resolve("app.js")).resolve("echarts/dist/echarts.min.js"), "utf8");
  } catch {
    throw new FileError("A chart saved as .html holds a copy of ECharts, read from the echarts package, which was not found: install it next to your application (npm install echarts), or save another format.", { path: "echarts/dist/echarts.min.js" });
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
<script>echarts.init(document.getElementById("chart")).setOption(${json(webOption(option, { width: mmToPx(e.widthMm) * 2, height: mmToPx(e.heightMm) * 2 }))});</script>
</body>
</html>
`;
}

export type ChartFormat = "svg" | "png" | "pdf" | "csv" | "json" | "html";
const FORMATS: readonly ChartFormat[] = ["svg", "png", "pdf", "csv", "json", "html"];

/** `Chart.toJSON()`. */
export interface ChartJson {
  formatVersion: string;
  kind: string;
  label: string;
  /** The values drawn. */
  data: unknown;
  /** The ECharts option. */
  option: Record<string, unknown>;
  warnings: string[];
}

export interface ChartKindInfo {
  kind: string;
  label: string;
  purpose: "data" | "model";
  doc: string;
  /** What it is drawn from: "dataset", "result" (a training), "outputs" (a prediction or an outputs file). */
  sources: Array<"dataset" | "result" | "outputs">;
  /** Columns it takes (null: none). */
  columns: { min: number; max: number; numeric: boolean } | null;
  groupBy: boolean;
  /** It compares predictions with the true values (outputs need them). */
  needsTruth: boolean;
  /** From outputs it also needs the fitted model (`model`). */
  needsFittedModel: boolean;
  /** It refits the model (slow): from a training result only. */
  refits: boolean;
  options: Array<{ name: string; type: string; default: unknown; choices: unknown[] | null; help: string | null }>;
}

/** Every chart, with what each needs. */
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
      purpose: s.purpose as "data" | "model",
      doc: s.doc,
      sources: [...(ds.has(s.kind) ? (["dataset"] as const) : []), ...(run.has(s.kind) ? (["result"] as const) : []), ...(out.has(s.kind) ? (["outputs"] as const) : [])],
      columns: s.inputs.columns ? { ...s.inputs.columns } : null,
      groupBy: !!s.inputs.groupBy,
      needsTruth: NEEDS_TRUTH.has(s.kind),
      needsFittedModel: NEEDS_FITTED_MODEL.has(s.kind),
      refits: !!s.refits,
      options: s.options.map((o) => ({ name: o.name, type: o.type, default: typeof o.default === "bigint" ? o.default.toString() : o.default, choices: o.choices ? [...o.choices] : null, help: o.doc ?? null })),
    }));
}

export { NEEDS_TRAINING };
