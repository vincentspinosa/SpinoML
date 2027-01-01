/**
 * Training results and model files.
 * - `TrainedModel` wraps a model file (`spinoml-model`), built by `buildModelFile` (with the training dataset's preprocessing) or read from a
 *   file (`parseModelFile`). `save` writes its JSON (`modelJsonText`).
 * - `TrainingResult` is the engine's `ExperimentResult`, and its
 *   files (outputs, metrics, report, predictions, training configuration).
 */
import { freeAfter } from "../../../src/engine/memory";
import { readSpinomlFile, readSpinomlValue } from "../internal/files";
import path from "node:path";
import { metricsCsv, metricsJson, outputsFile, predictionDataset, predictionsCsv, trainingConfigFileCore } from "../../../src/workflow/training-files";
import { unsupervisedDataset } from "../../../src/workflow/prediction-dataset";
import type { TrainingPreprocessing } from "../../../src/workflow/training";
import { buildModelFile } from "../../../src/evaluation/model-file";
import type { CanonicalDataset } from "../../../src/dataset/types";
import type { ExperimentResult, MetricSummary } from "../../../src/evaluation/protocol";
import { MODEL_FORMAT_VERSION, parseModelFile, type SpinomlModelFile } from "../../../src/models/bundle";
import { isClassificationTask } from "../../../src/models/registry";
import { modelJsonText } from "../../../src/registry/formats";
import { loadEcharts } from "../embedded/echarts";
import { preprocessingOfFile } from "../../../src/workflow/predict";
import { checkMessages } from "../../../src/pipeline/checks";
import { trainedColumn } from "../../../src/pipeline/conform";
import { buildReportModel } from "../../../src/report/model";
import { renderReportHtml } from "../../../src/report/html";
import { renderReportMarkdown } from "../../../src/report/markdown";
import { FileError, ModelFormatError, OptionError, UnsupportedFormatError, UnsupportedOperationError } from "../internal/errors";
import { loadEngine } from "../runtime/engine";
import { sha256Hex, writeAtomic } from "../runtime/fs";
import { writeText } from "../runtime/memory";
import { type Dataset, readingOf } from "../data/dataset";
import type { Row } from "../data/rows";
import { JSON_FORMAT_VERSION, plainJson } from "../internal/json";
import type { ModelInputSchema } from "./input-schema";
import type { ModelOutput, PredictOptions } from "./predict";
import type { RowSelection } from "./row-selection";
import { derived } from "../data/script";
import { protocolView, rowIndexer, type PreparedTraining } from "./train";

export interface ModelIdentity {
  /** The file's name (null for a model never saved or loaded). */
  fileName: string | null;
  modelType: string;
  /** "sha256:" + SHA-256 of the file's exact bytes (null for a model never saved or loaded). */
  modelFingerprint: string | null;
}

const FILE = new WeakMap<TrainedModel, SpinomlModelFile>();

/** A path with `ext` added when it has no extension. */
function withExt(p: string, ext: string): string {
  if (typeof p !== "string" || !p.trim()) throw new FileError("The output path is empty.", { path: String(p) });
  const abs = path.resolve(p);
  return path.extname(abs) ? abs : `${abs}${ext}`;
}

/** The format asked for, else the one of the file's ending (no ending: the first of the list). */
function formatFor(p: string, given: string | undefined, formats: readonly string[], where: string): string {
  const names = formats.map((x) => `"${x}"`).join(" or ");
  if (given !== undefined && !formats.includes(given)) throw new OptionError(`${where}: "format" is ${names}.`, { option: "format" });
  const ext = typeof p === "string" ? path.extname(p).slice(1).toLowerCase().replace(/^htm$/, "html") : "";
  if (given === undefined && ext && !formats.includes(ext)) throw new OptionError(`${where}: a ".${ext}" file is not one of the formats (${formats.map((x) => `.${x}`).join(", ")}). Change the name, or give "format": ${names}.`, { option: "format" });
  return given ?? (ext || formats[0]!);
}

/** The text of a model file. Only a very large forest is too long for one. */
const textOf = (file: SpinomlModelFile): string =>
  writeText("This model", null, "Train it with fewer trees, or with smaller ones: maxDepth, minSamplesLeaf or maxLeafNodes.", () => modelJsonText(file));

export class TrainedModel {
  readonly algorithmId: string;
  #identity: ModelIdentity;
  #schema: Promise<ModelInputSchema> | null = null;

  /** Use `result.model` or `Model.load`. */
  constructor(file: SpinomlModelFile, identity: Partial<ModelIdentity> = {}) {
    FILE.set(this, file);
    this.algorithmId = file.algorithmState.algorithmId;
    this.#identity = { fileName: identity.fileName ?? null, modelType: file.algorithmState.algorithmId, modelFingerprint: identity.modelFingerprint ?? null };
  }

  /** The model file's parameters. */
  get params(): Record<string, unknown> {
    return { ...((FILE.get(this)!.details?.params ?? {}) as Record<string, unknown>) };
  }
  get task(): string | null {
    return (FILE.get(this)!.details?.task as string | undefined) ?? null;
  }
  get target(): string | null {
    return FILE.get(this)!.targetName || null;
  }
  get featureNames(): string[] {
    return [...FILE.get(this)!.featureNames];
  }
  get labels(): string[] | null {
    const l = FILE.get(this)!.details?.labels as string[] | null | undefined;
    return l ? [...l] : null;
  }
  /** The model file carries the preprocessing that made its training data (applied to raw new data). */
  get embeddedPreprocessing(): boolean {
    return !!FILE.get(this)!.details?.fittedPipeline;
  }
  get modelIdentity(): ModelIdentity {
    return { ...this.#identity };
  }

  /** The model file object (what `save` writes). */
  toJSON(): Record<string, unknown> {
    return JSON.parse(textOf(FILE.get(this)!)) as Record<string, unknown>;
  }

  /** Write the model file. `.json` is added without an extension. */
  async save(file: string): Promise<string> {
    const p = withExt(file, ".json");
    const text = textOf(FILE.get(this)!);
    await writeAtomic(p, text);
    this.#identity = { ...this.#identity, fileName: path.basename(p), modelFingerprint: `sha256:${sha256Hex(text)}` };
    return p;
  }

  /**
   * Predict. `data` is one row or an array of rows as plain objects (JSON), a Dataset, or the path of
   * a CSV file. Rows are given as they are before the model's preprocessing, in the columns of
   * `inputSchema()`; other keys are ignored. Do not preprocess them yourself: the preprocessing is saved
   * in the model, and is applied before the prediction. For a Dataset or a file, `rowSelection` chooses the
   * rows: `null` (all), a list of 0-based indexes, or `{ start, stop, step }`.
   */
  async predict(data: Row | readonly Row[] | string | Dataset, options?: PredictOptions): Promise<ModelOutput>;
  async predict(data: Row | readonly Row[] | string | Dataset, rowSelection: RowSelection, options?: PredictOptions): Promise<ModelOutput>;
  async predict(data: unknown, second?: unknown, third?: PredictOptions): Promise<ModelOutput> {
    const { predictOne } = await import("./predict");
    return predictOne(this, data, second, third, "predict");
  }

  /** The columns a prediction needs, before the model's preprocessing: types, missing values, categories, ranges seen in training. */
  inputSchema(): Promise<ModelInputSchema> {
    this.#schema ??= import("./input-schema").then((m) => m.inputSchemaOf(FILE.get(this)!));
    return this.#schema.then((s) => structuredClone(s));
  }

  /** The same for one row, as a standard JSON Schema: to check a request or build a form. */
  async toJsonSchema(): Promise<Record<string, unknown>> {
    const { jsonSchemaOf } = await import("./input-schema");
    return jsonSchemaOf(await this.inputSchema());
  }

  /** Starts the worker threads and sends them the model, so that the first prediction is as fast as the next ones. */
  async warmUp(): Promise<void> {
    const { warmUp } = await import("./predict");
    await warmUp(this);
  }

  /** The model file object (internal: the predictions read it). */
  static fileOf(m: TrainedModel): SpinomlModelFile {
    return FILE.get(m)!;
  }
}

/** `Model.load`: a model file; it is never changed. */
export async function loadModelFile(file: string): Promise<TrainedModel> {
  if (typeof file !== "string" || !file) throw new FileError("Model.load: give the path of a model file.", { path: String(file) });
  const abs = path.resolve(file);
  const { text, bytes } = await readSpinomlFile(abs, ["spinoml-model"], "Model.load");
  return parseModel(text, bytes, path.basename(abs), "Model.load");
}

/** `Model.fromJSON`: the model file's object, its text or its bytes. */
export async function modelFromJSON(value: unknown): Promise<TrainedModel> {
  const { text, bytes } = await readSpinomlValue(value, ["spinoml-model"], "Model.fromJSON");
  return parseModel(text, bytes, null, "Model.fromJSON");
}

/** The version of a model file; undefined when the text is not one. */
function formatVersionOf(text: string): unknown {
  try {
    return (JSON.parse(text) as { formatVersion?: unknown } | null)?.formatVersion;
  } catch {
    return undefined;
  }
}

async function parseModel(text: string, bytes: Uint8Array, fileName: string | null, where: string): Promise<TrainedModel> {
  const at = fileName ? { file: fileName } : {};
  const version = formatVersionOf(text);
  if (version !== undefined && version !== MODEL_FORMAT_VERSION) throw new UnsupportedFormatError(`${where}: unsupported model file version ${String(version)} (SpinoML reads ${MODEL_FORMAT_VERSION}).`, { ...at, version });
  let parsed: SpinomlModelFile;
  try {
    parsed = await parseModelFile(text, fileName ?? undefined);
  } catch (err) {
    const m = (err as Error).message;
    throw new ModelFormatError(`${where}: ${m}`, at);
  }
  return new TrainedModel(parsed, { fileName, modelFingerprint: `sha256:${sha256Hex(bytes)}` });
}

export interface EvalSetView {
  name: string;
  rowIndexes: number[];
  yTrue: number[];
  predictions: number[];
  proba: number[][] | null;
  decision: number[] | null;
  scores: number[] | null;
  metrics: Record<string, unknown>;
  baselineMetrics: Record<string, unknown>;
}

const arr = (v: ArrayLike<number> | undefined | null): number[] | null => (v ? Array.from(v) : null);
const rows = (v: ArrayLike<number> | undefined | null, n: number): number[][] | null => {
  if (!v || !n) return null;
  const k = v.length / n;
  if (!Number.isInteger(k) || k < 1) return null;
  return Array.from({ length: n }, (_, i) => Array.from({ length: k }, (_, j) => v[i * k + j]!));
};
const plain = (v: unknown): unknown => (v === undefined ? null : JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : ArrayBuffer.isView(x) ? Array.from(x as unknown as ArrayLike<number>) : x))));

export interface TrainingOutputSet {
  name: string;
  rowIndexes: number[];
  yTrue: number[];
  predictions: number[];
  proba: number[][] | null;
  decision: number[] | null;
}

/** `TrainingResult.toJSON()`. */
export type TrainingResultJson = { formatVersion: string } & Pick<
  TrainingResult,
  "algorithmId" | "task" | "target" | "features" | "labels" | "protocol" | "summary" | "baselineSummary" | "splits" | "outputs" | "history" | "converged" | "nTrainRows" | "introspection" | "diagnostics" | "permutationImportance" | "warnings" | "explorationFit" | "preprocessing"
>;

/** A finished training: the engine's result, the model, and its files. */
export class TrainingResult {
  readonly model: TrainedModel;
  readonly algorithmId: string;
  /** The resolved task (regression, binary, multiclass, clustering, anomaly). */
  readonly task: string;
  readonly target: string | null;
  readonly features: string[];
  /** Class labels (classification): `yTrue` and `predictions` hold their indexes. */
  readonly labels: string[] | null;
  readonly protocol: Record<string, unknown>;
  readonly summary: Record<string, Record<string, MetricSummary>>;
  readonly baselineSummary: Record<string, Record<string, MetricSummary>>;
  readonly splits: Array<{ repeat: number; fold: number; nTrain: number; trainMetrics: Record<string, unknown>; evals: EvalSetView[]; converged: boolean | null; nIter: number | null; warnings: string[]; fitMs: number }>;
  /** The held-out predictions per evaluated set (the model outputs file). */
  readonly outputs: TrainingOutputSet[];
  /** Loss per epoch (MLP); null when the engine reports none (the other algorithms). */
  readonly history: { loss: number[] } | null;
  readonly converged: boolean | null;
  readonly nTrainRows: number;
  readonly introspection: Record<string, unknown> | null;
  readonly diagnostics: Record<string, unknown> | null;
  readonly trainingProfile: Record<string, unknown> | null;
  readonly permutationImportance: Record<string, unknown> | null;
  readonly warnings: string[];
  /** The training dataset was made by steps that learned from all its rows (an exploration, not an evaluation). */
  readonly explorationFit: boolean;
  /** The steps of the preparation kept in the model file (those of the dataset, then those of the script), or why they cannot be. */
  readonly preprocessing: { steps: number; unknownReason: string | null };
  readonly #r: ExperimentResult;
  readonly #p: PreparedTraining;

  /** Built by `train()`. */
  constructor(r: ExperimentResult, p: PreparedTraining, model: TrainedModel, progressLoss: number[] | null) {
    this.#r = r;
    this.#p = p;
    this.model = model;
    this.algorithmId = r.algorithmId;
    this.task = r.task;
    this.target = r.targetName;
    this.features = [...r.featureNames];
    this.labels = r.labels ? [...r.labels] : null;
    this.protocol = protocolView(r.protocol as unknown as Record<string, unknown>, p.dataset);
    this.summary = plain(r.summary) as TrainingResult["summary"];
    this.baselineSummary = plain(r.baselineSummary) as TrainingResult["baselineSummary"];
    const idx = rowIndexer(p);
    const evalName = (n: string) => p.evalLabel[n] ?? n;
    this.splits = r.splits.map((s) => ({
      repeat: s.repeat,
      fold: s.fold,
      nTrain: s.nTrain,
      trainMetrics: plain(s.trainMetrics) as Record<string, unknown>,
      evals: s.evals.map((e) => ({
        name: evalName(e.name),
        rowIndexes: e.rowIds.map(idx),
        yTrue: Array.from(e.yTrue),
        predictions: Array.from(e.predictions),
        proba: rows(e.proba, e.rowIds.length),
        decision: arr(e.decision),
        scores: arr(e.scores),
        metrics: plain(e.metrics) as Record<string, unknown>,
        baselineMetrics: plain(e.baselineMetrics) as Record<string, unknown>,
      })),
      converged: s.converged,
      nIter: s.nIter,
      warnings: [...s.warnings],
      fitMs: s.fitMs,
    }));
    this.outputs = outputsFile(r, p.evalLabel).sets.map((s) => ({ name: s.name, rowIndexes: s.rowIds.map(idx), yTrue: Array.from(s.yTrue), predictions: Array.from(s.predictions), proba: rows(s.proba, s.rowIds.length), decision: arr((s as { decision?: number[] }).decision) }));
    const intro = r.final.introspection;
    const lossHistory = intro && Array.isArray(intro.lossHistory) ? (intro.lossHistory as number[]) : null;
    this.history = lossHistory ? { loss: [...lossHistory] } : progressLoss ? { loss: [...progressLoss] } : null;
    this.converged = r.final.converged;
    this.nTrainRows = r.final.nTrainRows;
    this.introspection = intro ? (plain(intro) as Record<string, unknown>) : null;
    this.diagnostics = r.final.diagnostics ? (plain(r.final.diagnostics) as Record<string, unknown>) : null;
    this.trainingProfile = r.final.trainingProfile ? (plain(r.final.trainingProfile) as Record<string, unknown>) : null;
    this.permutationImportance = r.permutationImportance ? (plain(r.permutationImportance) as Record<string, unknown>) : null;
    this.warnings = [...p.warnings, ...r.warnings, ...checkMessages(r.checks)];
    this.explorationFit = !!p.train.explorationFit;
    this.preprocessing = { steps: (p.prep.fitted?.steps.length ?? 0) + (r.final.fittedPipeline?.steps.length ?? 0), unknownReason: p.prep.unknown };
  }

  /**
   * A training read back from its files (outputs, metrics, model): the
   * summaries, the splits' metrics, the warnings, the outputs and the model, as files hold them.
   */
  static async fromFiles(files: import("./training-files").TrainingFilesInput): Promise<import("./training-files").TrainingFiles> {
    const { TrainingFiles } = await import("./training-files");
    return TrainingFiles.read(files);
  }

  /** The engine's result (internal: the charts read it). */
  static resultOf(r: TrainingResult): ExperimentResult {
    return r.#r;
  }
  /** @internal */
  static preparedOf(r: TrainingResult): PreparedTraining {
    return r.#p;
  }

  /** The outputs file (`spinoml-model-outputs`: what the model charts read). */
  async saveOutputs(file: string): Promise<string> {
    const p = withExt(file, ".json");
    await writeAtomic(p, this.toOutputsJson());
    return p;
  }

  /** The outputs file's text: what `saveOutputs` writes. */
  toOutputsJson(): string {
    return JSON.stringify(outputsFile(this.#r, this.#p.evalLabel), null, 2);
  }

  /** The metrics: JSON (`spinoml-metrics-report`, default) or CSV (format, else the extension). */
  async saveMetrics(file: string, options: { format?: "json" | "csv" } = {}): Promise<string> {
    const format = formatFor(file, options.format, ["json", "csv"], "saveMetrics");
    const p = withExt(file, `.${format}`);
    await writeAtomic(p, format === "csv" ? this.toMetricsCsv() : this.toMetricsJson());
    return p;
  }

  /** The metrics as a CSV text: what `saveMetrics` writes. */
  toMetricsCsv(): string {
    return metricsCsv(this.#r, this.#p.evalLabel);
  }

  /** The metrics file's JSON text: what `saveMetrics` writes. */
  toMetricsJson(): string {
    return metricsJson(this.#r, this.#p.evalLabel);
  }

  /** The report: HTML (default) or Markdown (format, else the extension). */
  async saveReport(file: string, options: { format?: "html" | "md" } = {}): Promise<string> {
    const format = formatFor(file, options.format, ["html", "md"], "saveReport");
    const p = withExt(file, `.${format}`);
    await writeAtomic(p, format === "md" ? await this.toMarkdown() : await this.toHtml());
    return p;
  }

  /** The report as an HTML page: what `saveReport` writes. */
  async toHtml(): Promise<string> {
    return renderReportHtml(await this.#report());
  }

  /** The report in Markdown: what `saveReport` writes in a .md file. */
  async toMarkdown(): Promise<string> {
    return renderReportMarkdown(await this.#report());
  }

  async #report() {
    const [ex] = await Promise.all([loadEngine(), loadEcharts()]);
    const steps = this.#p.train.history.filter((v) => v.madeBy).map((v) => `Version ${v.version}: made by ${v.madeBy}.`);
    return freeAfter(ex, () => buildReportModel(ex, this.#r, { title: `${this.#r.algorithmId} — ${this.#p.train.name}`, fitted: preprocessingOfFile(FILE.get(this.model)!), lineage: steps }));
  }

  /** The predictions as CSV (held-out, or out-of-fold for a cross-validation). */
  async savePredictionsCsv(file: string): Promise<string> {
    const p = withExt(file, ".csv");
    await writeAtomic(p, this.toPredictionsCsv());
    return p;
  }

  /** The held-out predictions as a CSV text: what `savePredictionsCsv` writes. */
  toPredictionsCsv(): string {
    return predictionsCsv(this.#r, this.#p.evalLabel);
  }

  /**
   * The data with the predictions as new columns. With a target: the held-out rows only (never rows
   * the model learned from), with `predicted_<target>` and the probabilities. Without a target: every
   * row, with its cluster, or its anomaly label and score. `prediction_set` says
   * where each row comes from. The new columns have the role "exclude".
   */
  async toDataset(): Promise<Dataset> {
    const p = this.#p;
    const supervised = this.#r.task === "regression" || isClassificationTask(this.#r.task);
    if (supervised && (this.#r.protocol.kind === "none" || !this.outputs.length)) throw new UnsupportedOperationError("toDataset: this training has no held-out predictions (protocol \"none\").", {});
    const id = `${p.train.ds.id}-predictions`;
    const { dataset, outputIds } = await (supervised ? predictionDataset : unsupervisedDataset)(this.#r, p.dataset, id, p.evalLabel);
    return withPredictions(p.train, dataset, outputIds, this.#r.algorithmId);
  }

  /** The training configuration (`spinoml-training-config`): the `config` option of `train` reads it. */
  async saveTrainingConfig(file: string): Promise<string> {
    const p = withExt(file, ".json");
    await writeAtomic(p, JSON.stringify(this.toTrainingConfig(), null, 2));
    return p;
  }

  /** The training configuration file's object: give it as `config` to train the same way again. */
  toTrainingConfig(): Record<string, unknown> {
    return trainingConfigOf(this.#p, this.#r.params) as unknown as Record<string, unknown>;
  }

  /** The result as plain JSON, to store or to send to a page. Without the model (`result.model.toJSON()`). NaN and infinite numbers are null. */
  toJSON(): TrainingResultJson {
    const { algorithmId, task, target, features, labels, protocol, summary, baselineSummary, splits, outputs, history, converged, nTrainRows, introspection, diagnostics, permutationImportance, warnings, explorationFit, preprocessing } = this;
    return plainJson<TrainingResultJson>({ formatVersion: JSON_FORMAT_VERSION, algorithmId, task, target, features, labels, protocol, summary, baselineSummary, splits, outputs, history, converged, nTrainRows, introspection, diagnostics, permutationImportance, warnings, explorationFit, preprocessing });
  }
}

/** The handle of a dataset made of another's rows and predictions (the new columns are never features). */
export function withPredictions(from: import("../data/dataset").DatasetState, ds: CanonicalDataset, outputIds: readonly string[], algorithmId: string): Dataset {
  const roles = { ...from.roles, ...Object.fromEntries(outputIds.map((c) => [c, "exclude" as const])) };
  return derived(from, null, ds, `${from.name} — predictions (${algorithmId})`, `predictions of ${algorithmId}`, roles, from.prep, !!from.explorationFit);
}

/** The training configuration file of a training (the same core builder as its options). */
export function trainingConfigOf(p: PreparedTraining, params: Record<string, unknown>) {
  return trainingConfigFileCore({
    algorithm: p.spec,
    params: params as never,
    task: p.taskChoice,
    dataset: p.train.ds,
    datasetName: p.train.name,
    // K-means, isolation forest: the column that their result is compared with.
    targetId: p.targetId ?? p.input.truthId ?? null,
    featureIds: p.featureIds,
    roles: p.train.roles,
    script: p.script,
    protocol: p.protocol,
    validation: p.validation ? { mode: "dataset", datasetName: p.validation.name } : { mode: "split" },
    seed: p.seed,
  });
}

/** The model file of a training (with the training dataset's preprocessing). */
export async function modelFileOf(r: ExperimentResult, p: PreparedTraining, prep: TrainingPreprocessing): Promise<SpinomlModelFile> {
  // The columns of the data the experiment ran on (joined with a validation dataset).
  const ds = p.dataset;
  const cols = ds.columns.filter((c) => r.featureNames.includes(c.meta.name)).map(trainedColumn);
  return buildModelFile(r, { inputColumns: cols, fittedPipeline: prep.fitted ?? null, reading: readingOf(p.train) as Record<string, unknown> | null, prepared: prep.unknown, preparedRun: prep.run ?? null });
}

export { isClassificationTask };
