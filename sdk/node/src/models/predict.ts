/**
 * Prediction (SDK Implementation §14, §18.8, Step 10): No-Code's Predict on new rows.
 * - The model's preprocessing is replayed once, on data as imported only (`decidePrep`; when
 *   SpinoML cannot tell, `data_state` says); then No-Code's schema check (`schemaCheck`).
 * - Every row is predicted (`predictNewData` through the website's "predict.models" job, one job
 *   per model), then the selection is taken by row id: exact for every model and preprocessing
 *   (steps that depend on the row order or drop rows included). With a selection, the metrics are
 *   computed by the same code on the selected rows only (`metricRowIds`).
 * - `ModelOutput` is a plain object (JSON round trip); `saveCsv` / `saveOutputs` write No-Code's
 *   predictions CSV (`newPredictionsCsv`) and model outputs file (`predictionOutputs`).
 * - `predictMany` / `compareModels` / `PredictionRun`: several models on the same rows, Predict's
 *   comparison (`comparePredictions`) and standings (`rank.ts`), and the prediction run file.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { fileToRun, newPredictionsCsv, predictionOutputs, predictionRunFileCore, preprocessingOfFile, schemaCheck } from "../../../../src/app-core/predict";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import type { MetricValue } from "../../../../src/metrics/evaluate";
import { parseModelFile, type SpinomlModelFile } from "../../../../src/models/bundle";
import { getAlgorithm, hasAlgorithm, isClassificationTask } from "../../../../src/models/registry";
import { comparePredictions, type PredictionPair } from "../../../../src/predictions/compare-new-data";
import type { NewDataPrediction } from "../../../../src/predictions/predict";
import { ordinal, ranks, standingOrder, canRank } from "../../../../src/predictions/rank";
import { decidePrep, type PrepDecision } from "../../../../src/pipeline/lineage";
import { readArtifact, type PredictionRunFile } from "../../../../src/registry/formats";
import { Dataset, requireImported, snakeDeep, type DatasetState } from "../data/dataset";
import { EngineError, FileError, OptionError, SchemaMismatchError, UnsupportedFormatError, UnsupportedOperationError } from "../internal/errors";
import { ENGINE_ID, SDK_VERSION } from "../internal/version";
import { loadEngine } from "../runtime/engine";
import { readBytes, writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { resolveRowSelection, type RowSelection } from "./row-selection";
import { TrainedModel, type ModelIdentity } from "./trained";

export interface PredictOptions {
  /** Binary classification: the probability of the positive class above which it is predicted (default: the model's). */
  threshold?: number;
  /** Recorded in `metadata` (No-Code's prediction seed; no prediction step draws random numbers). Default "0". */
  seed?: string | number | bigint;
  /** When SpinoML cannot tell whether the rows are as imported or already preprocessed (No-Code asks): say it. */
  data_state?: "raw" | "preprocessed";
}

export interface MetricView {
  label: string;
  value: number | null;
  direction: string;
  ci: { low: number; high: number; method: string; level: number } | null;
  note: string | null;
}

export interface ModelOutput {
  predictions: Array<number | string | boolean>;
  /** Rows × classes (columns in `class_labels` order); Gaussian mixture: rows × components. */
  proba: number[][] | null;
  class_labels: string[] | null;
  /** Anomaly scores (isolation forest), distances to the centres (k-means), as the engine gives them. */
  scores: number[] | null;
  /** PCA: each row's coordinates on the components. */
  components: number[][] | null;
  threshold_applied: number | null;
  positive_class: string | null;
  extrapolation: { out_of_range: string[][]; mahalanobis_percentile: number[]; flagged: boolean[]; summary: { rows_out_of_range: number; rows_beyond_p99: number; per_feature: Record<string, number> } } | null;
  metrics: { status: "computed" | "no_ground_truth" | "not_applicable" | "unavailable"; reason: string | null; n: number | null; values: Record<string, MetricView> | null };
  /** Source data-row index of each prediction (in the order of the selection). */
  row_indexes: number[];
  /** Selected rows the model's preprocessing dropped (no prediction). */
  dropped_rows: number[];
  model_identity: ModelIdentity;
  metadata: {
    dataset_fingerprint: string;
    dataset_file_name: string | null;
    dataset_file_sha256: string | null;
    created_at: string;
    sdk_version: string;
    engine_version: string;
    runtime: "node";
    seed: string;
    threshold: number | null;
    row_selection: RowSelection;
    /** The model's preprocessing: replayed ("apply"), not ("skip"), and why; null when the model has none. */
    preprocessing: { mode: "apply" | "skip"; why: PrepDecision["why"] | "data_state"; columns: string[] } | null;
  };
  warnings: string[];
  embedded_preprocessing: boolean;
  /** No-Code's predictions CSV of these rows (Predict › Download). */
  saveCsv(file: string): Promise<string>;
  /** No-Code's model outputs file of these rows (Visualize Data reads it). */
  saveOutputs(file: string): Promise<string>;
}

interface Hidden {
  file: SpinomlModelFile;
  run: SpinomlModelFile;
  result: NewDataPrediction;
  data: CanonicalDataset;
  datasetName: string;
  label: string;
}
const HIDDEN = new WeakMap<object, Hidden>();

/** What a ModelOutput was made from (internal: charts draw its outputs). */
export function outputHidden(o: unknown): Hidden | undefined {
  return o && typeof o === "object" ? HIDDEN.get(o) : undefined;
}

const NO_METRICS = new Set(["clustering", "decomposition", "anomaly"]);

function seedOf(v: unknown, where: string): string {
  if (v === undefined) return "0";
  const s = typeof v === "bigint" ? v.toString() : typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? String(v) : typeof v === "string" ? v.trim() : "";
  if (!/^\d+$/.test(s)) throw new OptionError(`${where}: "seed" is a whole number ≥ 0 (digits).`, { option: "seed" });
  return s;
}

/** The rows of a prediction kept for a selection (row ids in the selection's order). */
function subset(r: NewDataPrediction, ids: readonly string[]): NewDataPrediction {
  const at = new Map(r.rowIds.map((id, i) => [id, i]));
  const pos = ids.map((id) => at.get(id)!);
  const width = r.proba ? r.proba.length / Math.max(1, r.rowIds.length) : 0;
  const cw = r.components ? r.components.length / Math.max(1, r.rowIds.length) : 0;
  const ex = r.extrapolation;
  const out: NewDataPrediction = {
    rowIds: pos.map((i) => r.rowIds[i]!),
    predictions: pos.map((i) => r.predictions[i]!),
    thresholdApplied: r.thresholdApplied,
    positiveClass: r.positiveClass,
    extrapolation: null,
    metrics: r.metrics,
    warnings: [...r.warnings],
    embeddedPreprocessing: r.embeddedPreprocessing,
  };
  if (r.proba) out.proba = pos.flatMap((i) => r.proba!.slice(i * width, (i + 1) * width));
  if (r.classLabels) out.classLabels = [...r.classLabels];
  if (r.scores) out.scores = pos.map((i) => r.scores![i]!);
  if (r.components) out.components = pos.flatMap((i) => r.components!.slice(i * cw, (i + 1) * cw));
  if (ex) {
    const outOfRange = pos.map((i) => [...ex.outOfRange[i]!]);
    const perFeature: Record<string, number> = Object.fromEntries(Object.keys(ex.summary.perFeature).map((f) => [f, 0]));
    for (const bad of outOfRange) for (const f of bad) perFeature[f] = (perFeature[f] ?? 0) + 1;
    const mp = pos.map((i) => ex.mahalanobisPercentile[i]!);
    out.extrapolation = { outOfRange, mahalanobisPercentile: mp, flagged: pos.map((i) => ex.flagged[i]!), summary: { rowsOutOfRange: outOfRange.filter((b) => b.length).length, rowsBeyondP99: mp.filter((p) => p > 99).length, perFeature } };
  }
  return out;
}

const rowsOf = (flat: number[] | undefined, n: number): number[][] | null => {
  if (!flat || !n) return null;
  const w = flat.length / n;
  return Array.from({ length: n }, (_, i) => flat.slice(i * w, (i + 1) * w));
};

function metricsView(r: NewDataPrediction, file: SpinomlModelFile, data: CanonicalDataset, predicted: number): ModelOutput["metrics"] {
  const task = String(file.details?.task ?? r.metrics?.task ?? "");
  const target = file.targetName;
  if (r.metrics) {
    const values: Record<string, MetricView> = {};
    for (const m of r.metrics.metrics as MetricValue[]) values[m.id] = { label: m.label, value: m.value, direction: m.direction, ci: m.ci ? { ...m.ci } : null, note: m.note ?? null };
    return { status: "computed", reason: null, n: r.metrics.n, values };
  }
  if (NO_METRICS.has(task) || !target) return { status: "not_applicable", reason: `A ${task || "model"} without a target has no metrics on new rows.`, n: null, values: null };
  if (!data.columns.some((c) => c.meta.name === target)) return { status: "no_ground_truth", reason: `The data has no column “${target}” (the target): no metrics.`, n: null, values: null };
  return { status: "unavailable", reason: predicted ? `No selected row has a known “${target}” the model can score (missing values, or classes not seen in training).` : "No row was predicted.", n: null, values: null };
}

/** The prediction of one model, as `trained.predict` gives it. */
async function predictOne(model: TrainedModel, data: unknown, row_selection: RowSelection, options: PredictOptions | undefined, where: string): Promise<ModelOutput> {
  return (await predictModels([model], data, row_selection, options, where))[0]!;
}

async function asDataset(v: unknown, where: string): Promise<Dataset> {
  if (v instanceof Dataset) return v;
  if (typeof v === "string") return Dataset.load(v);
  throw new OptionError(`${where}: "data" is a Dataset or the path of a CSV file.`, { option: "data" });
}

function checkOptions(o: unknown, where: string): PredictOptions {
  if (o === undefined || o === null) return {};
  if (typeof o !== "object" || Array.isArray(o)) throw new OptionError(`${where}: options must be an object.`, {});
  const bad = Object.keys(o).filter((k) => !["threshold", "seed", "data_state"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (options: threshold, seed, data_state).`, { unknown: bad });
  const p = o as PredictOptions;
  if (p.threshold !== undefined && !(typeof p.threshold === "number" && p.threshold >= 0 && p.threshold <= 1)) throw new OptionError(`${where}: "threshold" is a probability in [0, 1].`, { option: "threshold" });
  if (p.data_state !== undefined && p.data_state !== "raw" && p.data_state !== "preprocessed") throw new OptionError(`${where}: "data_state" is "raw" (as imported) or "preprocessed".`, { option: "data_state" });
  return p;
}

const labelOf = (m: TrainedModel) => (m.model_identity.file_name ? `${m.model_identity.file_name} (${m.algorithm_id})` : m.algorithm_id);

/** Several models on the same rows: one job per model, on the pool's workers. */
export async function predictModels(models: readonly TrainedModel[], data: unknown, row_selection: RowSelection, options: PredictOptions | undefined, where: string): Promise<ModelOutput[]> {
  if (!Array.isArray(models) || !models.length || !models.every((m) => m instanceof TrainedModel)) throw new OptionError(`${where}: give trained models (Model.load or result.model).`, {});
  const o = checkOptions(options, where);
  const seed = seedOf(o.seed, where);
  const d = await asDataset(data, where);
  const st: DatasetState = requireImported(d, "prediction");
  const ds = st.ds;
  // The selection first: nothing runs on a wrong one.
  const sel = resolveRowSelection(row_selection, ds.rowIds.length);
  const selIds = sel.map((i) => ds.rowIds[i]!);
  const labels = models.map(labelOf);
  for (let i = 0; i < labels.length; i++) for (let k = 2; labels.indexOf(labels[i]!) !== i; k++) labels[i] = `${labelOf(models[i]!)} #${k}`;
  const prepared = models.map((m, i) => {
    const file = TrainedModel.fileOf(m);
    const id = file.manifest.algorithmId;
    if (hasAlgorithm(id) && !getAlgorithm(id).supports.predictsNewData) throw new UnsupportedOperationError(`${where}: ${getAlgorithm(id).label} cannot predict new rows (as in scikit-learn). Its assignment of the training rows is in the training result: result.outputs.`, { algorithm_id: id });
    if (o.threshold !== undefined && file.details?.task !== "binary") throw new OptionError(`${where}: "threshold" applies to binary classification only (${labels[i]} is ${String(file.details?.task ?? "a v1 model")}).`, { option: "threshold" });
    // The model's preprocessing: once, on data as imported only.
    const fp = preprocessingOfFile(file);
    let prep: ModelOutput["metadata"]["preprocessing"] = null;
    let mode: "apply" | "skip" = "apply";
    if (fp) {
      const dec = decidePrep(fp, { prep: st.prep, columns: ds.columns.map((c) => c.meta.name) });
      if (dec.mode === "ask") {
        if (!o.data_state) {
          throw new OptionError(
            `${where}: SpinoML cannot tell whether “${st.name}” is as imported or already preprocessed for ${labels[i]} (its columns are those before and after its preprocessing${dec.columns.length ? `: ${dec.columns.join(", ")}` : ""}). Give data_state: "raw" to replay the model's preprocessing, or "preprocessed" to skip it.`,
            { option: "data_state", why: dec.why, columns: dec.columns },
          );
        }
        mode = o.data_state === "raw" ? "apply" : "skip";
        prep = { mode, why: "data_state", columns: [...dec.columns] };
      } else {
        mode = dec.mode;
        prep = { mode, why: dec.why, columns: [...dec.columns] };
      }
    }
    const check = schemaCheck(file, ds, mode);
    if (!check.ok) throw new SchemaMismatchError(`${where}: ${labels[i]} cannot read “${st.name}”: ${check.errors.join(" ")}`, { model: labels[i], errors: check.errors });
    return { model: m, file, run: fileToRun(file, mode), prep, warnings: check.warnings, label: labels[i]! };
  });
  const jobs = prepared.map((p) =>
    workerPool().submit<Array<{ result: NewDataPrediction | null; error: string | null }>>("predict.models", {
      dataset: ds,
      models: [{ file: p.run, label: p.label, ...(o.threshold !== undefined ? { threshold: o.threshold } : {}) }],
      ...(row_selection === null || row_selection === undefined ? {} : { metricRowIds: selIds }),
    }).promise,
  );
  const outs = await Promise.all(jobs);
  const createdAt = new Date().toISOString();
  return prepared.map((p, i) => {
    const r = outs[i]![0]!;
    if (!r.result) throw new EngineError(`${where}: ${p.label}: ${r.error}`, { causes: [r.error ?? ""] });
    const full = r.result;
    const predicted = new Set(full.rowIds);
    const keptIds = selIds.filter((id) => predicted.has(id));
    const rowIndexes = sel.filter((_, k) => predicted.has(selIds[k]!));
    const dropped = sel.filter((_, k) => !predicted.has(selIds[k]!));
    // In the selection's order (the data's order without one); the engine's own object when that is its order already.
    const same = keptIds.length === full.rowIds.length && keptIds.every((id, k) => id === full.rowIds[k]);
    const res = same ? full : subset(full, keptIds);
    const n = res.rowIds.length;
    const ex = res.extrapolation;
    const output = {
      predictions: [...res.predictions],
      proba: rowsOf(res.proba, n),
      class_labels: res.classLabels ? [...res.classLabels] : null,
      scores: res.scores ? [...res.scores] : null,
      components: rowsOf(res.components, n),
      threshold_applied: res.thresholdApplied,
      positive_class: res.positiveClass,
      extrapolation: ex ? { out_of_range: ex.outOfRange.map((b) => [...b]), mahalanobis_percentile: [...ex.mahalanobisPercentile], flagged: [...ex.flagged], summary: { rows_out_of_range: ex.summary.rowsOutOfRange, rows_beyond_p99: ex.summary.rowsBeyondP99, per_feature: { ...ex.summary.perFeature } } } : null,
      metrics: metricsView(res, p.file, ds, n),
      row_indexes: rowIndexes,
      dropped_rows: dropped,
      model_identity: p.model.model_identity,
      metadata: {
        dataset_fingerprint: ds.fingerprint,
        dataset_file_name: st.fileName,
        dataset_file_sha256: st.stamp?.sha256 ?? null,
        created_at: createdAt,
        sdk_version: SDK_VERSION,
        engine_version: ENGINE_ID,
        runtime: "node" as const,
        seed,
        threshold: res.thresholdApplied,
        row_selection: row_selection === undefined ? null : structuredClone(row_selection),
        preprocessing: p.prep,
      },
      warnings: [...p.warnings, ...res.warnings, ...(dropped.length ? [`${dropped.length} selected row(s) were dropped by the model's preprocessing: no prediction (see dropped_rows).`] : [])],
      embedded_preprocessing: res.embeddedPreprocessing,
    } as Omit<ModelOutput, "saveCsv" | "saveOutputs">;
    const hidden: Hidden = { file: p.file, run: p.run, result: res, data: ds, datasetName: st.name, label: p.label };
    Object.defineProperties(output, {
      saveCsv: { enumerable: false, value: async (f: string) => save(f, ".csv", newPredictionsCsv(hidden.result)) },
      saveOutputs: { enumerable: false, value: async (f: string) => save(f, ".json", JSON.stringify(predictionOutputs(hidden.file, hidden.result, hidden.data), null, 1)) },
    });
    HIDDEN.set(output, hidden);
    return output as ModelOutput;
  });
}

async function save(file: string, ext: string, text: string): Promise<string> {
  if (typeof file !== "string" || !file.trim()) throw new FileError("The output path is empty.", { path: String(file) });
  const p = path.extname(path.resolve(file)) ? path.resolve(file) : `${path.resolve(file)}${ext}`;
  await writeAtomic(p, text);
  return p;
}

export { predictOne };

/** Several models on the same rows and selection, in parallel on the pool (one job per model). */
export function predictMany(models: readonly TrainedModel[], data: string | Dataset, row_selection: RowSelection = null, options?: PredictOptions): Promise<ModelOutput[]> {
  return predictModels(models, data, row_selection, options, "predictMany");
}

// ── Comparison ───────────────────────────────────────────────────────────

export interface RankingView {
  /** One entry per metric that can rank models (No-Code's "Sort models by"). */
  metrics: Array<{ id: string; label: string; direction: string; standings: Array<{ model: string; value: number | null; rank: number | null; place: string | null }> }>;
}

function hiddenOf(outputs: readonly ModelOutput[], where: string): Hidden[] {
  if (!Array.isArray(outputs) || outputs.length < 2) throw new OptionError(`${where}: give at least two outputs of predict / predictMany.`, {});
  return outputs.map((o) => {
    const h = HIDDEN.get(o as object);
    if (!h) throw new OptionError(`${where}: compare the outputs returned by predict / predictMany (not copies).`, {});
    return h;
  });
}

/** Predict's comparison: every pair of models (tests and guards), and the standings per metric. */
export async function compareModels(outputs: readonly ModelOutput[]): Promise<{ pairs: unknown[]; ranking: RankingView | null }> {
  const where = "compareModels";
  const hs = hiddenOf(outputs, where);
  const data = hs[0]!.data;
  if (hs.some((h) => h.data.fingerprint !== data.fingerprint)) throw new OptionError(`${where}: the outputs must come from the same data.`, {});
  const ex = await loadEngine();
  const ok = hs.map((h) => ({ label: h.label, file: h.file, result: h.result }));
  const pairs: PredictionPair[] = ok.filter((m) => m.result.metrics).length > 1 ? comparePredictions(ex, data, ok) : [];
  const withMetrics = hs.filter((h) => h.result.metrics);
  let ranking: RankingView | null = null;
  if (withMetrics.length > 1) {
    const first = withMetrics[0]!.result.metrics!.metrics as MetricValue[];
    ranking = { metrics: [] };
    for (const m of first.filter(canRank)) {
      const values = hs.map((h) => (h.result.metrics?.metrics as MetricValue[] | undefined)?.find((x) => x.id === m.id)?.value ?? null);
      const r = ranks(m, values);
      const order = standingOrder(m, values);
      ranking.metrics.push({ id: m.id, label: m.label, direction: m.direction, standings: order.map((i) => ({ model: hs[i]!.label, value: values[i]!, rank: r[i]!, place: r[i] !== null ? ordinal(r[i]!) : null })) });
    }
  }
  return { pairs: snakeDeep(JSON.parse(JSON.stringify(pairs))) as unknown[], ranking };
}

// ── Prediction runs ──────────────────────────────────────────────────────

/** A prediction run (Predict's `spinoml-prediction-run` file): the models, their outputs, metrics and the comparison. */
export class PredictionRun {
  readonly #file: PredictionRunFile;

  private constructor(file: PredictionRunFile) {
    this.#file = file;
  }

  /** The run of these outputs (from predictMany, same data), with Predict's comparison. */
  static async of(outputs: readonly ModelOutput[]): Promise<PredictionRun> {
    const where = "PredictionRun.of";
    if (!Array.isArray(outputs) || !outputs.length) throw new OptionError(`${where}: give the outputs of predict / predictMany.`, {});
    const hs = outputs.map((o) => {
      const h = HIDDEN.get(o as object);
      if (!h) throw new OptionError(`${where}: use the outputs returned by predict / predictMany (not copies).`, {});
      return h;
    });
    const data = hs[0]!.data;
    if (hs.some((h) => h.data.fingerprint !== data.fingerprint)) throw new OptionError(`${where}: the outputs must come from the same data.`, {});
    const ex = await loadEngine();
    const done = hs.map((h) => ({ label: h.label, file: h.file, result: h.result }));
    const pairs = done.filter((m) => m.result.metrics).length > 1 ? comparePredictions(ex, data, done) : [];
    return new PredictionRun(predictionRunFileCore({ name: hs[0]!.datasetName, dataset: data }, done, pairs));
  }

  /** A prediction run file (Predict › Download, or `save`). */
  static async load(file: string): Promise<PredictionRun> {
    const { text } = await readSpinomlFile(file, ["spinoml-prediction-run"], "PredictionRun.load");
    let v: PredictionRunFile;
    try {
      v = readArtifact(text, ["prediction"]).items[0]!.value as PredictionRunFile;
    } catch (err) {
      throw new UnsupportedFormatError(`PredictionRun.load: ${(err as Error).message}`, { path: file });
    }
    if (v.format !== "spinoml-prediction-run") throw new UnsupportedFormatError("PredictionRun.load: this file is not a prediction run.", { path: file });
    return new PredictionRun(v);
  }

  get dataset(): { name: string; fingerprint: string } {
    return { ...this.#file.dataset };
  }
  get created_at(): string {
    return this.#file.createdAt;
  }
  /** The models of the run, as Predict adds them back (`importPredictionRun`). */
  async models(): Promise<TrainedModel[]> {
    return Promise.all(this.#file.models.map(async (m) => new TrainedModel(await parseModelFile(JSON.stringify(m)))));
  }
  /** Each model's label, predictions (with their labels), probabilities and metrics, as Predict shows an imported run. */
  get outputs(): Array<{ model: string; row_ids: string[]; predictions: Array<number | string>; proba: number[][] | null; class_labels: string[] | null; metrics: unknown }> {
    return this.#file.models.map((_m, i) => {
      const o = this.#file.outputs[i]?.output ?? null;
      const set = o?.sets[0];
      const labels = o?.labels ?? null;
      return {
        model: this.#file.outputs[i]?.model ?? `model ${i + 1}`,
        row_ids: set ? [...set.rowIds] : [],
        predictions: set ? set.predictions.map((p) => (labels ? (labels[p] ?? String(p)) : p)) : [],
        proba: set?.proba ? rowsOf(set.proba, set.rowIds.length) : null,
        class_labels: labels ? [...labels] : null,
        metrics: this.#file.metrics[i]?.metrics ? snakeDeep(JSON.parse(JSON.stringify(this.#file.metrics[i]!.metrics))) : null,
      };
    });
  }
  /** Predict's comparison stored with the run (snake_case). */
  get comparison(): unknown[] {
    return snakeDeep(JSON.parse(JSON.stringify(this.#file.comparison ?? []))) as unknown[];
  }
  /** The run file (internal: charts draw its outputs). */
  static fileOf(r: PredictionRun): PredictionRunFile {
    return r.#file;
  }

  toJSON(): PredictionRunFile {
    return JSON.parse(JSON.stringify(this.#file)) as PredictionRunFile;
  }
  /** Write the prediction run file (Predict's upload reads it). `.json` is added without an extension. */
  async save(file: string): Promise<string> {
    return save(file, ".json", JSON.stringify(this.#file, null, 2));
  }
}

export { isClassificationTask };
