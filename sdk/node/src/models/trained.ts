/**
 * Training results and model files (SDK Implementation §18.7, Step 8 D–E).
 * - `TrainedModel` wraps a model file (`spinoml-model`), built with the builder of Train ›
 *   Download model (`buildModelFileV2`, with the training dataset's preprocessing) or read from a
 *   file as No-Code reads one (`parseModelFile`). `save` writes No-Code's JSON (`modelJsonText`).
 * - `TrainingResult` is the engine's `ExperimentResult` with SDK names, and the Train › Download
 *   files (outputs, metrics, report, predictions, training configuration) from the same builders.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { metricsCsv, metricsJson, outputsFile, predictionsCsv, trainingConfigFileCore } from "../../../../src/app-core/training-files";
import type { TrainingPreprocessing } from "../../../../src/app-core/training";
import { buildModelFileV2 } from "../../../../src/evaluation/model-file";
import type { ExperimentResult } from "../../../../src/evaluation/protocol";
import { buildLinearForeignPayload, foreignPayloadToJson, listForeignOffers } from "../../../../src/export/foreign";
import { MODEL_FORMAT_VERSION, MODEL_FORMAT_VERSION_2, parseModelFile, type SpinomlModelFile } from "../../../../src/models/bundle";
import { getAlgorithm, isClassificationTask } from "../../../../src/models/registry";
import { modelJsonText } from "../../../../src/registry/formats";
import { buildReportModel } from "../../../../src/report/model";
import { renderReportHtml } from "../../../../src/report/html";
import { renderReportMarkdown } from "../../../../src/report/markdown";
import { FileError, ModelFormatError, OptionError, UnsupportedFormatError, UnsupportedOperationError } from "../internal/errors";
import { algorithmNames, toSdkKeys } from "../internal/names";
import { loadEngine } from "../runtime/engine";
import { readBytes, sha256Hex, writeAtomic } from "../runtime/fs";
import { protocolView, rowIndexer, type PreparedTraining } from "./train";

export interface ModelIdentity {
  /** The file's name (null for a model never saved or loaded). */
  file_name: string | null;
  model_type: string;
  /** "sha256:" + SHA-256 of the file's exact bytes (null for a model never saved or loaded). */
  model_fingerprint: string | null;
}

const FILE = new WeakMap<TrainedModel, SpinomlModelFile>();

/** A path with `ext` added when it has no extension. */
function withExt(p: string, ext: string): string {
  if (typeof p !== "string" || !p.trim()) throw new FileError("The output path is empty.", { path: String(p) });
  const abs = path.resolve(p);
  return path.extname(abs) ? abs : `${abs}${ext}`;
}

export class TrainedModel {
  readonly algorithm_id: string;
  #identity: ModelIdentity;

  /** Use `result.model` or `Model.load`. */
  constructor(file: SpinomlModelFile, identity: Partial<ModelIdentity> = {}) {
    FILE.set(this, file);
    this.algorithm_id = file.manifest.algorithmId;
    this.#identity = { file_name: identity.file_name ?? null, model_type: file.manifest.algorithmId, model_fingerprint: identity.model_fingerprint ?? null };
  }

  /** The model file's parameters (SDK names). */
  get params(): Record<string, unknown> {
    const p = (FILE.get(this)!.details?.params ?? {}) as Record<string, unknown>;
    let names;
    try {
      names = algorithmNames(this.algorithm_id);
    } catch {
      names = undefined;
    }
    return toSdkKeys(p, names);
  }
  get task(): string | null {
    return (FILE.get(this)!.details?.task as string | undefined) ?? null;
  }
  get target(): string | null {
    return FILE.get(this)!.targetName || null;
  }
  get feature_names(): string[] {
    return [...FILE.get(this)!.featureNames];
  }
  get labels(): string[] | null {
    const l = FILE.get(this)!.details?.labels as string[] | null | undefined;
    return l ? [...l] : null;
  }
  /** The model file carries the preprocessing that made its training data (applied to raw new data). */
  get embedded_preprocessing(): boolean {
    return !!FILE.get(this)!.details?.fittedPipeline;
  }
  get model_identity(): ModelIdentity {
    return { ...this.#identity };
  }

  /** The model file object (what `save` writes). */
  toJSON(): Record<string, unknown> {
    return JSON.parse(modelJsonText(FILE.get(this)!)) as Record<string, unknown>;
  }

  /** Write the model file (No-Code's Download model JSON; Predict and Train upload it). `.json` is added without an extension. */
  async save(file: string): Promise<string> {
    const p = withExt(file, ".json");
    const text = modelJsonText(FILE.get(this)!);
    await writeAtomic(p, text);
    this.#identity = { ...this.#identity, file_name: path.basename(p), model_fingerprint: `sha256:${sha256Hex(text)}` };
    return p;
  }

  /**
   * Predict (No-Code's Predict): every row, then the selection (`null`: all rows; a list of
   * 0-based indexes, negative from the end; or `{ start, stop, step }`, Python slices).
   */
  async predict(data: string | import("../data/dataset").Dataset, row_selection: import("./row-selection").RowSelection = null, options?: import("./predict").PredictOptions): Promise<import("./predict").ModelOutput> {
    const { predictOne } = await import("./predict");
    return predictOne(this, data, row_selection, options, "predict");
  }

  /** No-Code's foreign export (Train › Download, linear models): the linear payload for `format`. */
  async exportForeign(format: string, file: string): Promise<string> {
    const offers = listForeignOffers(this.algorithm_id);
    const offer = offers.find((o) => o.format === format);
    if (!offer || !offer.offered) {
      const ok = offers.filter((o) => o.offered).map((o) => o.format);
      throw new UnsupportedOperationError(`exportForeign: ${getAlgorithm(this.algorithm_id).label} has no ${JSON.stringify(format)} export${offer?.deferReason ? ` (${offer.deferReason})` : ""}. ${ok.length ? `Formats: ${ok.join(", ")}.` : "No foreign format is offered for this algorithm (linear models only)."}`, { format, offered: ok });
    }
    const p = withExt(file, ".json");
    await writeAtomic(p, foreignPayloadToJson(buildLinearForeignPayload(FILE.get(this)!)));
    return p;
  }

  /** The model file object (internal: predictions, Step 10). */
  static fileOf(m: TrainedModel): SpinomlModelFile {
    return FILE.get(m)!;
  }
}

/** `Model.load`: a model file as No-Code's Predict reads it; the file is never changed. */
export async function loadModelFile(file: string): Promise<TrainedModel> {
  if (typeof file !== "string" || !file) throw new FileError("Model.load: give the path of a model file.", { path: String(file) });
  const abs = path.resolve(file);
  const { text, bytes } = await readSpinomlFile(abs, ["spinoml-model"], "Model.load");
  let parsed: SpinomlModelFile;
  try {
    parsed = await parseModelFile(text, path.basename(abs));
  } catch (err) {
    const m = (err as Error).message;
    let version: unknown;
    try {
      version = (JSON.parse(text) as { modelFormatVersion?: unknown }).modelFormatVersion;
    } catch {
      version = undefined;
    }
    const known = version === undefined || version === MODEL_FORMAT_VERSION || version === MODEL_FORMAT_VERSION_2;
    if (!known) throw new UnsupportedFormatError(`Model.load: ${m}`, { path: abs, version });
    throw new ModelFormatError(`Model.load: ${m}`, { path: abs });
  }
  return new TrainedModel(parsed, { file_name: path.basename(abs), model_fingerprint: `sha256:${sha256Hex(bytes)}` });
}

export interface EvalSetView {
  name: string;
  row_indexes: number[];
  y_true: number[];
  predictions: number[];
  proba: number[][] | null;
  decision: number[] | null;
  scores: number[] | null;
  components: number[][] | null;
  metrics: Record<string, unknown>;
  baseline_metrics: Record<string, unknown>;
}

const arr = (v: ArrayLike<number> | undefined | null): number[] | null => (v ? Array.from(v) : null);
const rows = (v: ArrayLike<number> | undefined | null, n: number): number[][] | null => {
  if (!v || !n) return null;
  const k = v.length / n;
  if (!Number.isInteger(k) || k < 1) return null;
  return Array.from({ length: n }, (_, i) => Array.from({ length: k }, (_, j) => v[i * k + j]!));
};
const plain = (v: unknown): unknown => (v === undefined ? null : JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : ArrayBuffer.isView(x) ? Array.from(x as unknown as ArrayLike<number>) : x))));
const snakeKeys = (o: Record<string, unknown>, map: Record<string, string>) => Object.fromEntries(Object.entries(o).map(([k, v]) => [map[k] ?? k, v]));

export interface TrainingOutputSet {
  name: string;
  row_indexes: number[];
  y_true: number[];
  predictions: number[];
  proba: number[][] | null;
  decision: number[] | null;
}

/** A finished training: the engine's result with SDK names, the model, and the Train › Download files. */
export class TrainingResult {
  readonly model: TrainedModel;
  readonly algorithm_id: string;
  /** The resolved task (regression, binary, multiclass, clustering, anomaly, decomposition). */
  readonly task: string;
  readonly target: string | null;
  readonly features: string[];
  /** Class labels (classification): `y_true` and `predictions` hold their indexes. */
  readonly labels: string[] | null;
  readonly protocol: Record<string, unknown>;
  readonly summary: Record<string, Record<string, unknown>>;
  readonly baseline_summary: Record<string, Record<string, unknown>>;
  readonly splits: Array<{ repeat: number; fold: number; n_train: number; train_metrics: Record<string, unknown>; evals: EvalSetView[]; converged: boolean | null; n_iter: number | null; warnings: string[]; fit_ms: number }>;
  /** The held-out predictions per evaluated set (No-Code's model outputs file). */
  readonly outputs: TrainingOutputSet[];
  /** Loss per epoch (MLP); null when the engine reports none (the other algorithms). */
  readonly history: { loss: number[] } | null;
  readonly converged: boolean | null;
  readonly n_train_rows: number;
  readonly introspection: Record<string, unknown> | null;
  readonly diagnostics: Record<string, unknown> | null;
  readonly training_profile: Record<string, unknown> | null;
  readonly permutation_importance: Record<string, unknown> | null;
  readonly warnings: string[];
  /** The training dataset was made by steps that learned from all its rows (No-Code's exploration notice). */
  readonly exploration_fit: boolean;
  /** The training dataset's preprocessing is in the model file (steps), or why it cannot be. */
  readonly preprocessing: { steps: number; unknown_reason: string | null };
  readonly #r: ExperimentResult;
  readonly #p: PreparedTraining;

  /** Built by `train()`. */
  constructor(r: ExperimentResult, p: PreparedTraining, model: TrainedModel, progressLoss: number[] | null) {
    this.#r = r;
    this.#p = p;
    this.model = model;
    this.algorithm_id = r.algorithmId;
    this.task = r.task;
    this.target = r.targetName;
    this.features = [...r.featureNames];
    this.labels = r.labels ? [...r.labels] : null;
    this.protocol = protocolView(r.protocol as unknown as Record<string, unknown>, p.dataset);
    this.summary = plain(r.summary) as TrainingResult["summary"];
    this.baseline_summary = plain(r.baselineSummary) as TrainingResult["baseline_summary"];
    const idx = rowIndexer(p);
    const evalName = (n: string) => p.evalLabel[n] ?? n;
    this.splits = r.splits.map((s) => ({
      repeat: s.repeat,
      fold: s.fold,
      n_train: s.nTrain,
      train_metrics: plain(s.trainMetrics) as Record<string, unknown>,
      evals: s.evals.map((e) => ({
        name: evalName(e.name),
        row_indexes: e.rowIds.map(idx),
        y_true: Array.from(e.yTrue),
        predictions: Array.from(e.predictions),
        proba: rows(e.proba, e.rowIds.length),
        decision: arr(e.decision),
        scores: arr(e.scores),
        components: rows(e.components, e.rowIds.length),
        metrics: plain(e.metrics) as Record<string, unknown>,
        baseline_metrics: plain(e.baselineMetrics) as Record<string, unknown>,
      })),
      converged: s.converged,
      n_iter: s.nIter,
      warnings: [...s.warnings],
      fit_ms: s.fitMs,
    }));
    this.outputs = r.task === "decomposition" ? [] : outputsFile(r, p.evalLabel).sets.map((s) => ({ name: s.name, row_indexes: s.rowIds.map(idx), y_true: Array.from(s.yTrue), predictions: Array.from(s.predictions), proba: rows(s.proba, s.rowIds.length), decision: arr((s as { decision?: number[] }).decision) }));
    const intro = r.final.introspection;
    const lossHistory = intro && Array.isArray(intro.lossHistory) ? (intro.lossHistory as number[]) : null;
    this.history = lossHistory ? { loss: [...lossHistory] } : progressLoss ? { loss: [...progressLoss] } : null;
    this.converged = r.final.converged;
    this.n_train_rows = r.final.nTrainRows;
    this.introspection = intro ? (plain(intro) as Record<string, unknown>) : null;
    this.diagnostics = r.final.diagnostics ? (plain(r.final.diagnostics) as Record<string, unknown>) : null;
    this.training_profile = r.final.trainingProfile ? (plain(r.final.trainingProfile) as Record<string, unknown>) : null;
    this.permutation_importance = r.permutationImportance ? (snakeKeys(plain(r.permutationImportance) as Record<string, unknown>, { evalSet: "eval_set", nRepeats: "n_repeats", perSplit: "per_split", stdAcrossSplits: "std_across_splits" })) : null;
    this.warnings = [...p.warnings, ...r.warnings];
    this.exploration_fit = !!p.train.explorationFit;
    this.preprocessing = { steps: p.prep.fitted?.steps.length ?? 0, unknown_reason: p.prep.unknown };
  }

  /**
   * A training read back from its files (No-Code's Train › Upload: outputs, metrics, model): the
   * summaries, the splits' metrics, the warnings, the outputs and the model, as files hold them.
   */
  static async fromFiles(files: import("./training-files").TrainingFilesInput): Promise<import("./training-files").TrainingFiles> {
    const { TrainingFiles } = await import("./training-files");
    return TrainingFiles.read(files);
  }

  /** The engine's result (internal: charts, Step 11). */
  static resultOf(r: TrainingResult): ExperimentResult {
    return r.#r;
  }
  static preparedOf(r: TrainingResult): PreparedTraining {
    return r.#p;
  }

  /** Train › Download outputs (`spinoml-model-outputs`: what Visualize Data's model charts read). */
  async saveOutputs(file: string): Promise<string> {
    if (this.#r.task === "decomposition") throw new UnsupportedOperationError("saveOutputs: a decomposition has no predictions (No-Code offers no outputs file for it).", {});
    const p = withExt(file, ".json");
    await writeAtomic(p, JSON.stringify(outputsFile(this.#r, this.#p.evalLabel), null, 2));
    return p;
  }

  /** Train › Download metrics: JSON (`spinoml-metrics-report`, default) or CSV (format, else the extension). */
  async saveMetrics(file: string, options: { format?: "json" | "csv" } = {}): Promise<string> {
    const format = options.format ?? (path.extname(file).toLowerCase() === ".csv" ? "csv" : "json");
    if (format !== "json" && format !== "csv") throw new OptionError('saveMetrics: "format" is "json" or "csv".', { option: "format" });
    const p = withExt(file, `.${format}`);
    await writeAtomic(p, format === "csv" ? metricsCsv(this.#r, this.#p.evalLabel) : metricsJson(this.#r, this.#p.evalLabel));
    return p;
  }

  /** Train › Download report: HTML (default) or Markdown (format, else the extension). */
  async saveReport(file: string, options: { format?: "html" | "md" } = {}): Promise<string> {
    const format = options.format ?? (path.extname(file).toLowerCase() === ".md" ? "md" : "html");
    if (format !== "html" && format !== "md") throw new OptionError('saveReport: "format" is "html" or "md".', { option: "format" });
    const ex = await loadEngine();
    const model = buildReportModel(ex, this.#r, { title: `${this.#r.algorithmId} — ${this.#p.train.name}` });
    const p = withExt(file, `.${format}`);
    await writeAtomic(p, format === "md" ? renderReportMarkdown(model) : renderReportHtml(model));
    return p;
  }

  /** Train › Download predictions (held-out, or out-of-fold for a cross-validation). */
  async savePredictionsCsv(file: string): Promise<string> {
    if (this.#r.task === "decomposition") throw new UnsupportedOperationError("savePredictionsCsv: a decomposition has no predictions.", {});
    const p = withExt(file, ".csv");
    await writeAtomic(p, predictionsCsv(this.#r, this.#p.evalLabel));
    return p;
  }

  /** Train › Download training configuration (`spinoml-training-config`): Train's upload reads it. */
  async saveTrainingConfig(file: string): Promise<string> {
    const p = withExt(file, ".json");
    await writeAtomic(p, JSON.stringify(trainingConfigOf(this.#p, this.#r.params), null, 2));
    return p;
  }
}

/** The training configuration file of a training (Train's `choices()`, the same core builder). */
export function trainingConfigOf(p: PreparedTraining, params: Record<string, unknown>) {
  return trainingConfigFileCore({
    algorithm: p.spec,
    params: params as never,
    task: p.taskChoice,
    dataset: p.train.ds,
    datasetName: p.train.name,
    targetId: p.targetId,
    featureIds: p.featureIds,
    protocol: p.protocol,
    validation: p.validation ? { mode: "dataset", datasetName: p.validation.name } : { mode: "split" },
    answer: null,
    seed: p.seed,
    checkpointEveryEpochs: 0,
    search: { strategy: "grid", iterations: 10, metric: "auto", spaces: {} },
  })!;
}

/** The model file of a training: Train › Download model (with the training dataset's preprocessing). */
export async function modelFileOf(r: ExperimentResult, p: PreparedTraining, prep: TrainingPreprocessing): Promise<SpinomlModelFile> {
  // Train › Download model reads the columns of the data the experiment ran on (joined with a validation dataset).
  const ds = p.dataset;
  const cols = ds.columns.filter((c) => r.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) }));
  return buildModelFileV2(r, { inputColumns: cols, fittedPipeline: prep.fitted ?? null });
}

export { isClassificationTask };
