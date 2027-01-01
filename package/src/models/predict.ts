/**
 * Prediction: a trained model on new rows.
 * - The model's preprocessing is replayed once, on data as imported only (`decidePrep`; when
 *   SpinoML cannot tell, `dataState` says); then the schema check (`schemaCheck`).
 * - Every row is predicted (`predictNewData` through the "predict.models" job, one job
 *   per model), then the selection is taken by row id: exact for every model and preprocessing
 *   (steps that depend on the row order or drop rows included). With a selection, the metrics are
 *   computed by the same code on the selected rows only (`metricRowIds`).
 * - `ModelOutput` is a plain object (JSON round trip); `saveCsv` / `saveOutputs` write the
 *   predictions CSV (`newPredictionsCsv`) and model outputs file (`predictionOutputs`).
 * - `predictMany` / `compareModels` / `PredictionRun`: several models on the same rows, Predict's
 *   comparison (`comparePredictions`) and standings (`rank.ts`), and the prediction run file.
 */
import { engineTooSmall, isEngineFull } from "../runtime/memory";
import { freeAfter } from "../../../src/engine/memory";
import type { TrainingProfile } from "../../../src/engine/profile-api";
import { unknownNames } from "../internal/options";
import { checkSignal, throwIfAborted } from "../internal/abort";
import { readSpinomlFile, readSpinomlValue } from "../internal/files";
import { JSON_FORMAT_VERSION, plainJson } from "../internal/json";
import { isRow, rowsForModel, type ModelColumn, type Row } from "../data/rows";
import { modelColumns } from "./input-schema";
import { sharedKey } from "../runtime/shared";
import path from "node:path";
import { fileToRun, newPredictionsCsv, predictionOutputs, predictionRunFileCore, preprocessingOfFile, schemaCheck } from "../../../src/workflow/predict";
import type { CanonicalDataset, StoredColumnType } from "../../../src/dataset/types";
import type { MetricValue } from "../../../src/metrics/evaluate";
import { parseModelFile, type SpinomlModelFile } from "../../../src/models/bundle";
import { isClassificationTask } from "../../../src/models/registry";
import { comparePredictions, type PredictionPair } from "../../../src/predictions/compare-new-data";
import type { NewDataPrediction } from "../../../src/predictions/predict";
import { ordinal, ranks, standingOrder, canRank } from "../../../src/predictions/rank";
import { subsetRows } from "../../../src/workflow/script-run";
import { alike } from "../../../src/pipeline/conform";
import type { ExperimentResult } from "../../../src/evaluation/protocol";
import { decideData, farColumns, rangesOf, shownBy, signsOf, type Shown, type TrainedRange } from "../../../src/pipeline/evidence";
import { changedBy, restOf, type PrepDecision } from "../../../src/pipeline/lineage";
import { readArtifact, type PredictionRunFile } from "../../../src/registry/formats";
import { asImported, Dataset, datasetOfRows, loadLike, otherValues, preparedOrigin, readOtherwise, type Reading, requireImported, stateOf, type DatasetState } from "../data/dataset";
import { EngineError, FileError, OptionError, PreprocessingStateError, SchemaMismatchError, UnsupportedFormatError } from "../internal/errors";
import { shownAs } from "../internal/shown";
import { ENGINE_ID, PACKAGE_VERSION } from "../internal/version";
import { loadEngine } from "../runtime/engine";
import { writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { resolveRowSelection, type RowSelection } from "./row-selection";
import { newPredictionDataset } from "../../../src/workflow/prediction-dataset";
import { TrainedModel, withPredictions, type ModelIdentity } from "./trained";

export interface PredictOptions {
  /** Binary classification: the probability of the positive class above which it is predicted (default: the model's). */
  threshold?: number;
  /** Recorded in `metadata` (no prediction step draws random numbers). Default "0". */
  seed?: string | number | bigint;
  /** When SpinoML cannot tell whether the rows are as imported or already preprocessed: say it. */
  dataState?: "raw" | "preprocessed";
  /** false: the extrapolation flags are not computed (`extrapolation` is null). Default true. */
  extrapolation?: boolean;
  /** false: no metrics, even when the data has the target. Default true. */
  metrics?: boolean;
  /** Stops the prediction, which then throws CancelledError. */
  signal?: AbortSignal;
}
const OPTION_KEYS: readonly string[] = ["threshold", "seed", "dataState", "extrapolation", "metrics", "signal"];

export interface MetricView {
  label: string;
  value: number | null;
  direction: string;
  ci: { low: number; high: number; method: string; level: number } | null;
  note: string | null;
}

export interface ModelOutput {
  predictions: Array<number | string | boolean>;
  /** Rows × classes (columns in `classLabels` order). */
  proba: number[][] | null;
  classLabels: string[] | null;
  /** Anomaly scores (isolation forest), distances to the centres (k-means), as the engine gives them. */
  scores: number[] | null;
  thresholdApplied: number | null;
  positiveClass: string | null;
  extrapolation: { outOfRange: string[][]; mahalanobisPercentile: number[]; flagged: boolean[]; summary: { rowsOutOfRange: number; rowsBeyondP99: number; perFeature: Record<string, number> } } | null;
  metrics: { status: "computed" | "skipped" | "no_ground_truth" | "not_applicable" | "unavailable"; reason: string | null; n: number | null; values: Record<string, MetricView> | null };
  /** Source data-row index of each prediction (in the order of the selection). */
  rowIndexes: number[];
  /** Selected rows the model's preprocessing dropped (no prediction). */
  droppedRows: number[];
  modelIdentity: ModelIdentity;
  metadata: {
    datasetFingerprint: string;
    datasetFileName: string | null;
    datasetFileSha256: string | null;
    createdAt: string;
    spinomlVersion: string;
    engineVersion: string;
    seed: string;
    threshold: number | null;
    rowSelection: RowSelection;
    /** The model's preprocessing: replayed ("apply"), not ("skip"), and why; null when the model has none. */
    preprocessing: { mode: "apply" | "skip"; why: "same_run" | "first_steps" | "training_data" | "raw_columns" | "dataState"; columns: string[] } | null;
  };
  warnings: string[];
  embeddedPreprocessing: boolean;
  /** The predictions CSV of these rows. */
  saveCsv(file: string): Promise<string>;
  /** The model outputs file of these rows (`Chart.create` reads it). */
  saveOutputs(file: string): Promise<string>;
  /** The predictions as a CSV text: what `saveCsv` writes. */
  toCsvText(): string;
  /** The model outputs file's text: what `saveOutputs` writes. */
  toOutputsJson(): string;
  /** The fields above as plain JSON, to send to a page. NaN and infinite numbers are null. */
  toJSON(): ModelOutputJson;
  /** The predicted rows with the predictions as new columns (`predicted_<target>`, probabilities; the cluster, or the anomaly label and score). */
  toDataset(): Promise<Dataset>;
}

/** `ModelOutput.toJSON()`. */
export type ModelOutputJson = { formatVersion: string } & Omit<ModelOutput, "saveCsv" | "saveOutputs" | "toCsvText" | "toOutputsJson" | "toJSON" | "toDataset">;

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

/** The file a worker runs: one object per model and mode, so that it is sent to each worker once. */
const SKIPPED = new WeakMap<SpinomlModelFile, SpinomlModelFile>();
function runFile(file: SpinomlModelFile, mode: "apply" | "skip"): SpinomlModelFile {
  if (mode === "apply") return file;
  let run = SKIPPED.get(file);
  if (!run) SKIPPED.set(file, (run = fileToRun(file, mode)));
  return run;
}
/** The model with the rest of its preparation only, for rows that went through its first steps. */
function withRest(file: SpinomlModelFile, from: number, ds: CanonicalDataset): SpinomlModelFile {
  return from ? { ...file, details: { ...file.details!, fittedPipeline: restOf(preprocessingOfFile(file)!, from, ds) as unknown as Record<string, unknown> } } : file;
}

const NO_METRICS = new Set(["clustering", "anomaly"]);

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

function metricsView(r: NewDataPrediction, file: SpinomlModelFile, data: CanonicalDataset, predicted: number, asked: boolean): ModelOutput["metrics"] {
  if (!asked) return { status: "skipped", reason: "Not asked for (metrics: false).", n: null, values: null };
  const task = String(file.details?.task ?? r.metrics?.task ?? "");
  const target = file.targetName;
  if (r.metrics) {
    const values: Record<string, MetricView> = {};
    for (const m of r.metrics.metrics as MetricValue[]) values[m.id] = { label: m.label, value: m.value, direction: m.direction, ci: m.ci ? { ...m.ci } : null, note: m.note ?? null };
    return { status: "computed", reason: null, n: r.metrics.n, values };
  }
  if (NO_METRICS.has(task) || !target) return { status: "not_applicable", reason: `A ${task || "model"} without a target has no metrics on new rows.`, n: null, values: null };
  if (!data.columns.some((c) => c.meta.name === target && (!data.id.startsWith("rows") || c.valid.some(Boolean)))) return { status: "no_ground_truth", reason: `The data has no column “${target}” (the target): no metrics.`, n: null, values: null };
  return { status: "unavailable", reason: predicted ? `No selected row has a known “${target}” the model can score (missing values, or classes not seen in training).` : "No row was predicted.", n: null, values: null };
}

/** The prediction of one model, as `trained.predict` gives it. */
export async function predictOne(model: TrainedModel, data: unknown, second: unknown, third: PredictOptions | undefined, where: string): Promise<ModelOutput> {
  // `predict(data, options)`: a selection is null, a list, or { start, stop, step }.
  const isOptions = isRow(second) && Object.keys(second).length > 0 && !Object.keys(second).some((k) => k === "start" || k === "stop" || k === "step");
  if (isOptions && third !== undefined) throw new OptionError(`${where}: the second argument is the row selection: null, a list of indexes, or { start, stop, step }.`, {});
  return (await predictModels([model], data, isOptions ? null : (second as RowSelection), isOptions ? (second as PredictOptions) : third, where))[0]!;
}

/** Starts every worker, sends it the model and predicts one row there. */
export async function warmUp(model: TrainedModel): Promise<void> {
  const pool = workerPool();
  await pool.ready();
  const { columns } = await model.inputSchema();
  const row = Object.fromEntries(columns.map((c) => [c.name, c.min ?? (c.type === "Boolean" ? true : c.type === "Date" ? "2024-01-15" : c.type === "Datetime" ? "2024-01-15T12:00:00Z" : c.type === "Integer" || c.type === "Float" ? 1 : (c.categories?.[0] ?? "text"))]));
  // Two rounds: every worker takes one job in each. A row the model refuses still sends it the model.
  for (let i = 0; i < 2; i++) await Promise.all(Array.from({ length: pool.options.workers }, () => predictModels([model], row, null, { dataState: "raw" }, "warmUp").catch(() => undefined)));
}

/** Rows as objects → the columns the models read, in the types they were trained on. */
async function rowsDataset(models: readonly TrainedModel[], rows: unknown, state: PredictOptions["dataState"], where: string, notes: string[]): Promise<Dataset> {
  const columns = new Map<string, ModelColumn>();
  for (const m of models) {
    const file = TrainedModel.fileOf(m);
    for (const c of modelColumns(state === "preprocessed" ? runFile(file, "skip") : file)) {
      const known = columns.get(c.name);
      if (!known) columns.set(c.name, c);
      else if (c.needed && !known.needed) columns.set(c.name, { ...known, needed: true });
    }
  }
  return datasetOfRows(await rowsForModel(isRow(rows) ? [rows] : rows, [...columns.values()], where, notes));
}

type Decision = Omit<PrepDecision, "why"> & { why: PrepDecision["why"] | "dataState"; /** What makes the data look already prepared, in words. */ because?: string | null };
/** What the lineage of a dataset says is certain; what its column names say is not. */
const CERTAIN: ReadonlySet<string> = new Set(["same_run", "first_steps", "training_data"]);

/** Does the model prepare these rows? Known from their lineage or their columns, or said by the caller. Null: the model holds no preparation, and nothing was done to the rows. */
function decide(file: SpinomlModelFile, d: Dataset, state: PredictOptions["dataState"]): Decision | null {
  const fp = preprocessingOfFile(file);
  const { ds, prep } = stateOf(d);
  const given: Decision | null = state ? { mode: state === "raw" ? "apply" : "skip", why: "dataState", columns: [], from: 0 } : null;
  const needed = () => new Set(modelColumns(file).filter((c) => c.needed).map((c) => c.name));
  // Steps that the model does not hold (before a join): their values were learned in the run of the training, or in another one.
  const lost = file.details?.prepared && prep?.kind === "unknown" ? prep.learned : undefined;
  if (lost && lost.run !== file.details!.preparedRun) return given ?? { mode: "refuse", why: "other_values", columns: lost.ops, from: 0 };
  if (!fp) {
    // Trained on data as imported, on rows that a script changed.
    const ops = !file.details?.prepared && prep?.kind === "fitted" ? changedBy(prep.fitted) : [];
    return !ops.length || asImported(d, needed()) ? null : (given ?? { mode: "refuse", why: "other_values", columns: ops, from: 0 });
  }
  const dec = decideData(fp, { prep, fingerprint: ds.fingerprint, shown: shownBy(ds) });
  if (CERTAIN.has(dec.why)) return dec;
  if (dec.why === "other_values" && asImported(d, needed())) return { mode: "apply", why: "raw_columns", columns: [], from: 0 };
  return given ?? dec;
}

/** The same for plain rows: as they were before the preparation, unless they come from a prepared dataset, or show that they are prepared. */
function decideRows(file: SpinomlModelFile, rows: readonly unknown[], state: PredictOptions["dataState"]): Decision | null {
  const fp = preprocessingOfFile(file);
  if (state) return fp ? { mode: state === "raw" ? "apply" : "skip", why: "dataState", columns: [], from: 0 } : null;
  const origin = preparedOrigin(rows);
  const known = origin && decide(file, origin, undefined);
  if (known && (known.mode !== "apply" || known.from)) return known;
  if (!fp) return null;
  const list = rows.filter(isRow);
  const shown: Shown = { rows: list.length, names: [...new Set(list.flatMap((r) => Object.keys(r)))], values: (name) => list.map((r) => r[name]) };
  const signs = signsOf(fp, shown);
  if (signs.says === "prepared") return { mode: "refuse", why: "looks_prepared", columns: signs.columns, from: 0, because: signs.because };
  return { mode: "apply", why: "dataState", columns: [], from: 0, because: signs.because };
}

/** Whether the predictions are the same with the preparation of the model and without it: nobody then needs to say if it was done. */
async function sameEitherWay(file: SpinomlModelFile, ds: CanonicalDataset, inline: boolean): Promise<boolean> {
  const answer = async (mode: "apply" | "skip") => {
    const run = runFile(file, mode);
    const [r] = await workerPool().submit<Array<{ result: NewDataPrediction | null; error: string | null }>>("predict.models", { dataset: ds, models: [{ file: { $shared: sharedKey(run) }, label: "model" }], skip: { metrics: true, extrapolation: true } }, { shared: new Map([[sharedKey(run), run]]), inline }).promise;
    return r!.result;
  };
  const [prepared, asItIs] = await Promise.all([answer("apply"), answer("skip")]);
  // Without its preparation, the model cannot read these data: they are not prepared.
  if (!asItIs) return true;
  const close = (a: readonly unknown[], b: readonly unknown[]) => a.length === b.length && a.every((v, i) => v === b[i] || (typeof v === "number" && Math.abs(v - (b[i] as number)) <= 1e-9 * Math.max(1, Math.abs(v))));
  return !!prepared && close(prepared.predictions, asItIs.predictions) && close(prepared.proba ?? [], asItIs.proba ?? []) && close(prepared.scores ?? [], asItIs.scores ?? []);
}

/** The columns of `d` that a model reads with another type, with the type it reads: that of the prepared columns when the file is already prepared. */
function otherTypes(models: readonly TrainedModel[], d: Dataset, state: PredictOptions["dataState"]): Array<{ name: string; type: StoredColumnType }> {
  const read = (m: TrainedModel) => (decide(TrainedModel.fileOf(m), d, state)?.mode === "skip" ? runFile(TrainedModel.fileOf(m), "skip") : TrainedModel.fileOf(m));
  const wanted = new Map(models.flatMap((m) => modelColumns(read(m)).filter((c) => c.needed).map((c) => [c.name, c.type] as const)));
  return d.columns.flatMap((c) => (wanted.has(c.name) && !alike(c.type, wanted.get(c.name)!) ? [{ name: c.name, type: wanted.get(c.name)! }] : []));
}

const readingOfModel = (m: TrainedModel) => (TrainedModel.fileOf(m).details?.reading as unknown as Reading | undefined) ?? null;
const neededColumns = (m: TrainedModel) => modelColumns(TrainedModel.fileOf(m)).filter((c) => c.needed);

/** A dataset loaded with other options than the training file, whose values would be wrong: refused, with the options to give. */
async function checkReading(m: TrainedModel, d: Dataset, label: string, where: string): Promise<void> {
  const other = await readOtherwise(d, readingOfModel(m), neededColumns(m), alike);
  if (!other) return;
  const names = other.columns.slice(0, 3).map((c) => `“${c.name}” is ${c.here} here and ${c.there} with the options of the training file`);
  throw new SchemaMismatchError(`${where}: “${d.name}” is not read as the training file of ${label} was: ${names.join(", ")}. Give the path of the file, or load it with the same options: ${JSON.stringify(other.options)}. (If this file is written another way, load it with the options that are right for it.)`, { model: label, columns: other.columns.map((c) => c.name), options: other.options });
}

/** What the reading of a file has to say about the columns that a model reads. */
function readingNotes(d: Dataset, m: TrainedModel): string[] {
  const needed = neededColumns(m).map((c) => c.name);
  const footer = readingOfModel(m)?.footer;
  const last = footer ? [`The training file was read without its last ${footer > 1 ? `${footer} lines` : "line"} (skipFooterRows), and “${d.name}” was read entirely. If it ends with a total too, load it with Dataset.load(file, { skipFooterRows: ${footer} }), and give the dataset.`] : [];
  return [...last, ...d.warnings].filter((w) => !/ its role is "id"/.test(w) && (!w.startsWith('Column "') || needed.some((n) => w.startsWith(`Column "${n}"`))));
}

async function asDataset(models: readonly TrainedModel[], v: unknown, state: PredictOptions["dataState"], where: string): Promise<Dataset> {
  if (v instanceof Dataset) return v;
  if (typeof v === "string") {
    // A file is read as the one of the training (its marks for numbers, dates and missing values), with its types: a class written 1, 2, 3 stays a category.
    const already = (m: TrainedModel, x: Dataset) => {
      const dec = decide(TrainedModel.fileOf(m), x, state);
      return dec?.mode === "skip" || dec?.why === "looks_prepared";
    };
    const readings = [...new Map(models.map((m) => [JSON.stringify(readingOfModel(m)), readingOfModel(m)])).values()];
    let like = readings.find(Boolean) ?? null;
    // A file that a script already prepared was written by SpinoML, with the usual marks.
    if (like) {
      const usual = await Dataset.load(v).catch(() => null);
      if (usual && !usual.needsFixing && models.some((m) => already(m, usual))) like = null;
    }
    let d = await loadLike(v, like);
    if (!d.needsFixing && models.some((m) => already(m, d) && decide(TrainedModel.fileOf(m), d, state)?.mode === "refuse")) return d;
    const columns = d.needsFixing ? [] : otherTypes(models, d, state);
    if (columns.length) d = await loadLike(v, like, columns);
    // Models of files written in different ways: one reading must suit them all.
    if (like) for (const r of readings.filter((x) => x !== like)) {
      const other = otherValues(d, await loadLike(v, r, columns), models.flatMap(neededColumns), alike)[0];
      if (other) throw new OptionError(`${where}: the models learned from files written in different ways, and “${other.name}” is ${other.here} or ${other.there} in this one. Load it with the right options (Dataset.load), and give the dataset.`, { option: "data", column: other.name });
    }
    return d;
  }
  throw new OptionError(`${where}: "data" is one row or an array of rows ({ column: value }), a Dataset, or the path of a CSV file.`, { option: "data" });
}

function checkOptions(o: unknown, where: string): PredictOptions {
  if (o === undefined || o === null) return {};
  if (typeof o !== "object" || Array.isArray(o)) throw new OptionError(`${where}: options must be an object.`, {});
  const bad = Object.keys(o).filter((k) => !OPTION_KEYS.includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${unknownNames(bad, OPTION_KEYS)} (options: ${OPTION_KEYS.join(", ")}).`, { unknown: bad });
  const p = o as PredictOptions;
  if (p.threshold !== undefined && !(typeof p.threshold === "number" && p.threshold >= 0 && p.threshold <= 1)) throw new OptionError(`${where}: "threshold" is a probability in [0, 1].`, { option: "threshold" });
  if (p.dataState !== undefined && p.dataState !== "raw" && p.dataState !== "preprocessed") throw new OptionError(`${where}: "dataState" is "raw" (as imported) or "preprocessed".`, { option: "dataState" });
  for (const k of ["extrapolation", "metrics"] as const) if (p[k] !== undefined && typeof p[k] !== "boolean") throw new OptionError(`${where}: "${k}" is true or false.`, { option: k });
  throwIfAborted(checkSignal(p.signal, where));
  return p;
}

/** Data that the model must not read as they are: the error says what was seen, and what to give. */
function refuse(dec: Decision | null, the: string, m: TrainedModel, label: string, where: string): void {
  const rows = the === "these rows";
  const fp = preprocessingOfFile(TrainedModel.fileOf(m));
  const say = `say it with dataState: "raw". If the steps of the model prepared ${rows ? "them" : "it"}, with the values that they learned in the training: dataState: "preprocessed"`;
  if (dec?.mode === "ask") {
    throw new OptionError(
      `${where}: SpinoML cannot tell whether ${the} is as imported or already preprocessed for ${label} (its columns are those before and after its preprocessing${dec.columns.length ? `: ${dec.columns.join(", ")}` : ""}). Give dataState: "raw" to replay the model's preprocessing, or "preprocessed" to skip it.`,
      { option: "dataState", why: dec.why, columns: dec.columns },
    );
  }
  if (dec?.why === "looks_prepared") {
    throw new PreprocessingStateError(`${where}: ${the} ${rows ? "look" : "looks"} already prepared: ${dec.because}. ${label} prepares new data itself: give ${rows ? "them as they were" : "it as it was"} before any preparation. If these values are right as they are, ${say}.`, { model: label, columns: dec.columns, option: "dataState" });
  }
  if (rows && dec?.mode === "apply" && dec.from) throw new PreprocessingStateError(`${where}: these rows went through the first steps of ${label} only. Give the dataset that they come from, or the rows as they were imported.`, { model: label });
  if (dec?.mode === "refuse") {
    const prepared = TrainedModel.fileOf(m).details?.prepared;
    const own = fp || prepared ? " with values of its own, not those that the model learned" : ", and the training data did not";
    throw new PreprocessingStateError(
      `${where}: ${the} went through ${dec.columns.join(", ")}${own}: the predictions of ${label} would be wrong. ${prepared ? HOLD : `Give the rows as they were imported${fp ? ": the model prepares them itself" : ""}.`} (If they are what the model reads, give dataState: "${prepared && fp ? "raw" : "preprocessed"}".)`,
      { model: label, operations: dec.columns },
    );
  }
}

/** For a model that does not hold the first steps of its preparation. */
const HOLD = 'The model does not hold these steps: give them as the "script" of train, and it will prepare new data itself (datasets are put together before, in a script of their own).';

/** A training as a chart that predicts on other data reads it: with the whole preparation of its model, from where these data are. */
export function runOnData(run: ExperimentResult, m: TrainedModel, d: Dataset, where: string, notes: string[]): ExperimentResult {
  const file = TrainedModel.fileOf(m);
  const fp = preprocessingOfFile(file);
  const { ds, name } = requireImported(d, "charts");
  const dec = decide(file, d, undefined);
  const give = 'Give the data as they were before any preparation, or leave "dataset" out: the chart is then drawn on the training data.';
  if (dec?.mode === "refuse") throw new PreprocessingStateError(`${where}: “${name}” ${dec.why === "looks_prepared" ? `looks already prepared: ${dec.because}` : `went through ${dec.columns.join(", ")}${fp ? " with values of its own, not those that the model learned" : ", and the training data did not"}`}. ${give}`, { model: labelOf(m), columns: dec.columns });
  if (dec?.because) notes.push(`In “${name}”, ${dec.because}: it may be prepared already, and the model prepared it again. ${give}`);
  const steps = fp && dec?.mode !== "skip" ? (dec?.from ? restOf(fp, dec.from, ds) : fp) : null;
  return { ...run, final: { ...run.final, fittedPipeline: steps } };
}

/** The numbers that the model read in the training: before the preparation it holds, if it holds one. */
function trainedRanges(file: SpinomlModelFile): TrainedRange[] {
  const fp = preprocessingOfFile(file);
  const profile = file.details?.trainingProfile as unknown as TrainingProfile | null | undefined;
  return fp ? rangesOf(fp.inputSchema, fp.inputRoles) : (profile?.featureNames.map((name, j) => ({ name, lo: profile.min[j]!, hi: profile.max[j]! })) ?? []);
}

/** Most columns away from the training data, or one of them very far: another unit, or data that were not prepared like those of the training. */
function farFrom(file: SpinomlModelFile, ds: CanonicalDataset, said: boolean): string[] {
  const ranges = trainedRanges(said ? { ...file, details: { ...file.details!, fittedPipeline: null } } : file);
  const away = farColumns(ranges, shownBy(ds), 1);
  const [far] = away.length * 2 >= ranges.length ? away : farColumns(ranges, shownBy(ds), 10);
  if (!far) return [];
  return [`These rows are far from the training data: ${far}. Check the units. ${said ? "If these rows are not prepared yet, leave dataState out: the model prepares them." : "If the training data were prepared before SpinoML read them (scaled, for example), the model does not know it: prepare these rows in the same way, with the same values."}`];
}

const labelOf = (m: TrainedModel) => (m.modelIdentity.fileName ? `${m.modelIdentity.fileName} (${m.algorithmId})` : m.algorithmId);

/** Several models on the same rows: one job per model, on the pool's workers. */
export async function predictModels(models: readonly TrainedModel[], data: unknown, rowSelection: RowSelection, options: PredictOptions | undefined, where: string): Promise<ModelOutput[]> {
  if (!Array.isArray(models) || !models.length || !models.every((m) => m instanceof TrainedModel)) throw new OptionError(`${where}: give trained models (Model.load or result.model).`, {});
  const o = checkOptions(options, where);
  const seed = seedOf(o.seed, where);
  const fromRows = Array.isArray(data) || isRow(data);
  const rowNotes: string[] = [];
  const labels = models.map(labelOf);
  for (let i = 0; i < labels.length; i++) for (let k = 2; labels.indexOf(labels[i]!) !== i; k++) labels[i] = `${labelOf(models[i]!)} #${k}`;
  // Plain rows are decided first: the columns to read are those before the preparation, or those after it.
  const ofRows = fromRows ? models.map((m) => decideRows(TrainedModel.fileOf(m), Array.isArray(data) ? data : [data], o.dataState)) : null;
  ofRows?.forEach((dec, i) => refuse(dec, "these rows", models[i]!, labels[i]!, where));
  const ready = !!ofRows?.some((dec) => dec?.mode === "skip");
  if (ready && ofRows!.some((dec) => dec?.mode === "apply")) throw new OptionError(`${where}: these rows are prepared for some of the models only: give each model the rows it reads, one call at a time.`, {});
  const d = fromRows ? await rowsDataset(models, data, ready ? "preprocessed" : undefined, where, rowNotes) : await asDataset(models, data, o.dataState, where);
  const st: DatasetState = requireImported(d, "prediction");
  const ds = st.ds;
  // The selection first: nothing runs on a wrong one.
  const sel = resolveRowSelection(rowSelection, ds.rowIds.length);
  const selIds = sel.map((i) => ds.rowIds[i]!);
  if (data instanceof Dataset) for (const [i, m] of models.entries()) await checkReading(m, d, labels[i]!, where);
  const decisions = await Promise.all(models.map(async (m, i): Promise<Decision | null> => {
    const dec = ofRows ? ofRows[i]! : decide(TrainedModel.fileOf(m), d, o.dataState);
    return dec?.mode === "ask" && (await sameEitherWay(TrainedModel.fileOf(m), ds, fromRows)) ? { mode: "apply", why: "raw_columns", columns: [], from: 0, because: dec.because ?? null } : dec;
  }));
  const prepared = models.map((m, i) => {
    const file = TrainedModel.fileOf(m);
    if (o.threshold !== undefined && file.details?.task !== "binary") throw new OptionError(`${where}: "threshold" applies to binary classification only (${labels[i]} is ${String(file.details?.task ?? "another task")}).`, { option: "threshold" });
    // The model's preprocessing: once, on data as imported only.
    const fp = preprocessingOfFile(file);
    const notes = typeof data === "string" ? readingNotes(d, m) : [...rowNotes];
    const dec = decisions[i]!;
    const the = fromRows ? "these rows" : `“${st.name}”`;
    refuse(dec, the, m, labels[i]!, where);
    const mode = dec?.mode === "skip" ? "skip" : "apply";
    const prep = fp && dec ? ({ mode, why: dec.why, columns: [...dec.columns] } as ModelOutput["metadata"]["preprocessing"]) : null;
    if (dec && o.dataState && CERTAIN.has(dec.why) && (o.dataState === "raw") !== (mode === "apply")) notes.push(`${the} ${mode === "skip" ? "was already prepared by the model's own steps" : "is as imported, or went through the first steps of the model only"}: dataState: "${o.dataState}" is not followed.`);
    if (dec?.because && !o.dataState) notes.push(`${fromRows ? "In these rows" : `In ${the}`}, ${dec.because}: ${fromRows ? "they" : "it"} may be prepared already, and the model prepared ${fromRows ? "them" : "it"} again. Give new data as they were before any preparation. If these values are right, say it with dataState: "raw".`);
    const madeBy = fromRows ? preparedOrigin(Array.isArray(data) ? data : [data]) : d;
    const lost = madeBy && stateOf(madeBy).prep;
    const sameRun = lost?.kind === "unknown" && !!lost.learned && lost.learned.run === file.details?.preparedRun;
    if (file.details?.prepared && !sameRun) {
      const [far] = o.dataState ? [] : farColumns(trainedRanges(file), shownBy(ds), 10);
      const why = `${labels[i]} learned from data prepared before the training (${file.details.prepared})`;
      if (far) throw new PreprocessingStateError(`${where}: ${the} ${fromRows ? "are" : "is"} not prepared like the training data: ${far}. ${why}. ${HOLD} (If these values are those that the model reads, say it with dataState: "${fp ? "raw" : "preprocessed"}".)`, { model: labels[i]!, option: "dataState" });
      notes.push(`${why}, and does not hold that preparation: these rows must have gone through the same steps, with the values learned then.`);
    }
    const run = withRest(runFile(file, mode), dec?.from ?? 0, ds);
    const check = schemaCheck(mode === "skip" ? file : run, ds, mode);
    if (!check.ok) {
      const types = otherTypes([m], d, o.dataState);
      const headerless = readingOfModel(m)?.options.header === false && !!st.scanResult?.headerPresent;
      const help = headerless ? ' The training file had no line of column names: load this one with Dataset.load(file, { header: "absent" }), or give predict the path of the file.' : check.errors.every((e) => e.includes(": convert it first")) ? "" : fp ? (types.length ? ` Read the data with the types of the training: Dataset.load(file, { columns: ${JSON.stringify(types)} }), or give predict the path of the file.` : "") : ` This model holds no preprocessing: it reads its features as they were when it was trained (${file.featureNames.slice(0, 6).join(", ")}${file.featureNames.length > 6 ? "…" : ""}). ${file.details?.prepared ? `The training data were prepared before (${file.details.prepared}).` : "A model trained with \"script\", or on the result of a script, holds its preparation, and prepares the new rows itself."}`;
      throw new SchemaMismatchError(`${where}: ${labels[i]} cannot read “${st.name}”: ${check.errors.join(" ")}${help}`, { model: labels[i], errors: check.errors });
    }
    return { model: m, file, run, prep, warnings: [...notes, ...check.warnings], label: labels[i]! };
  });
  // Without preprocessing to replay (whose steps can read the rows before), only the selected rows are computed.
  const some = new Set(selIds);
  const chosen = some.size > 0 && some.size < ds.rowIds.length && prepared.some((p) => p.prep?.mode !== "apply") ? await subsetRows(ds, ds.rowIds.filter((id) => some.has(id)), ds.id) : ds;
  const jobs = prepared.map((p) =>
    workerPool().submit<Array<{ result: NewDataPrediction | null; error: string | null }>>("predict.models", {
      dataset: p.prep?.mode === "apply" ? ds : chosen,
      models: [{ file: { $shared: sharedKey(p.run) }, label: p.label, ...(o.threshold !== undefined ? { threshold: o.threshold } : {}) }],
      ...(rowSelection === null || rowSelection === undefined ? {} : { metricRowIds: selIds }),
      skip: { metrics: o.metrics === false, extrapolation: o.extrapolation === false },
    }, { shared: new Map([[sharedKey(p.run), p.run]]), inline: fromRows, ...(o.signal ? { signal: o.signal } : {}) }).promise,
  );
  const outs = await Promise.all(jobs);
  const createdAt = new Date().toISOString();
  return prepared.map((p, i) => {
    const r = outs[i]![0]!;
    const missing = /^Missing value in column (.+) at row (\d+) — /.exec(r.error ?? "");
    if (missing) {
      const read = ds.rowIds.filter((id) => some.has(id));
      const [column, row] = [missing[1]!, ds.rowIds.indexOf(read[Number(missing[2])]!)];
      throw new SchemaMismatchError(`${where}: row ${row} has no value for “${column}”, and ${p.label} has no step that fills missing values. Give the value, or train the model with such a step (for example impute_simple).`, { model: p.label, column, row });
    }
    if (!r.result && /^Column "/.test(r.error ?? "") && p.prep?.mode === "apply") throw new PreprocessingStateError(`${where}: ${p.label}: ${r.error}`, { model: p.label, causes: [r.error!] });
    if (!r.result && isEngineFull(r.error)) throw engineTooSmall(st.name, new Error(r.error!));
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
      classLabels: res.classLabels ? [...res.classLabels] : null,
      scores: res.scores ? [...res.scores] : null,
      thresholdApplied: res.thresholdApplied,
      positiveClass: res.positiveClass,
      extrapolation: ex ? { outOfRange: ex.outOfRange.map((b) => [...b]), mahalanobisPercentile: [...ex.mahalanobisPercentile], flagged: [...ex.flagged], summary: { rowsOutOfRange: ex.summary.rowsOutOfRange, rowsBeyondP99: ex.summary.rowsBeyondP99, perFeature: { ...ex.summary.perFeature } } } : null,
      metrics: metricsView(res, p.file, ds, n, o.metrics !== false),
      rowIndexes: rowIndexes,
      droppedRows: dropped,
      modelIdentity: p.model.modelIdentity,
      metadata: {
        datasetFingerprint: ds.fingerprint,
        datasetFileName: st.fileName,
        datasetFileSha256: st.stamp?.sha256 ?? null,
        createdAt: createdAt,
        spinomlVersion: PACKAGE_VERSION,
        engineVersion: ENGINE_ID,
        seed,
        threshold: res.thresholdApplied,
        rowSelection: rowSelection === undefined ? null : structuredClone(rowSelection),
        preprocessing: p.prep,
      },
      warnings: [...new Set([...p.warnings, ...(p.prep?.mode === "apply" || !res.extrapolation ? [] : farFrom(p.file, ds, !!p.prep)), ...res.warnings]), ...(dropped.length ? [`${dropped.length} selected row(s) were dropped by the model's preprocessing: no prediction (see droppedRows).`] : [])],
      embeddedPreprocessing: res.embeddedPreprocessing,
    } as Omit<ModelOutputJson, "formatVersion">;
    const hidden: Hidden = { file: p.file, run: p.run, result: res, data: ds, datasetName: st.name, label: p.label };
    Object.defineProperties(output, {
      saveCsv: { enumerable: false, value: async (f: string) => save(f, ".csv", (output as ModelOutput).toCsvText()) },
      saveOutputs: { enumerable: false, value: async (f: string) => save(f, ".json", (output as ModelOutput).toOutputsJson()) },
      toCsvText: { enumerable: false, value: () => newPredictionsCsv(hidden.result) },
      toOutputsJson: { enumerable: false, value: () => JSON.stringify(predictionOutputs(hidden.file, hidden.result, hidden.data), null, 1) },
      toJSON: { enumerable: false, value: () => plainJson<ModelOutputJson>({ formatVersion: JSON_FORMAT_VERSION, ...output }) },
      toDataset: {
        enumerable: false,
        value: async () => {
          const { dataset, outputIds } = await newPredictionDataset(hidden.result, hidden.data, `${hidden.data.id}-predictions`, String(hidden.file.details?.task ?? ""), hidden.file.targetName, hidden.file.details?.labelType);
          return withPredictions(st, dataset, outputIds, hidden.file.algorithmState.algorithmId);
        },
      },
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



/** Several models on the same rows and selection, in parallel on the pool (one job per model). */
export function predictMany(models: readonly TrainedModel[], data: Row | readonly Row[] | string | Dataset, rowSelection: RowSelection = null, options?: PredictOptions): Promise<ModelOutput[]> {
  return predictModels(models, data, rowSelection, options, "predictMany");
}

// ── Comparison ───────────────────────────────────────────────────────────

export interface RankingView {
  /** One entry per metric that can rank models. */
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

/** `compareModels`: plain JSON. */
export interface ModelComparison {
  formatVersion: string;
  /** Every pair of models, with the statistical test that applies to them. */
  pairs: PredictionPair[];
  /** The models from the best to the worst, for each metric (null: no metrics). */
  ranking: RankingView | null;
}

/** Compares models on the same rows: every pair of models (tests and guards), and the standings per metric. */
export async function compareModels(outputs: readonly ModelOutput[]): Promise<ModelComparison> {
  const where = "compareModels";
  const hs = hiddenOf(outputs, where);
  const data = hs[0]!.data;
  if (hs.some((h) => h.data.fingerprint !== data.fingerprint)) throw new OptionError(`${where}: the outputs must come from the same data.`, {});
  const ex = await loadEngine();
  const ok = hs.map((h) => ({ label: h.label, file: h.file, result: h.result }));
  const pairs: PredictionPair[] = ok.filter((m) => m.result.metrics).length > 1 ? freeAfter(ex, () => comparePredictions(ex, data, ok)) : [];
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
  return { formatVersion: JSON_FORMAT_VERSION, pairs: JSON.parse(JSON.stringify(pairs)) as PredictionPair[], ranking };
}

// ── Prediction runs ──────────────────────────────────────────────────────

/** A prediction run (a `spinoml-prediction-run` file): the models, their outputs, metrics and the comparison. */
export class PredictionRun {
  readonly #file: PredictionRunFile;

  private constructor(file: PredictionRunFile) {
    this.#file = file;
  }

  /** The run of these outputs (from predictMany, same data), with the comparison of the models. */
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
    const pairs = done.filter((m) => m.result.metrics).length > 1 ? freeAfter(ex, () => comparePredictions(ex, data, done)) : [];
    return new PredictionRun(predictionRunFileCore({ name: hs[0]!.datasetName, dataset: data }, done, pairs));
  }

  /** A prediction run file (written by `save`). */
  static async load(file: string): Promise<PredictionRun> {
    const { text } = await readSpinomlFile(file, ["spinoml-prediction-run"], "PredictionRun.load");
    return PredictionRun.#read(text, "PredictionRun.load");
  }

  /** A prediction run from memory: its object (`toJSON`), the JSON text, or the file's bytes. */
  static async fromJSON(value: unknown): Promise<PredictionRun> {
    const { text } = await readSpinomlValue(value, ["spinoml-prediction-run"], "PredictionRun.fromJSON");
    return PredictionRun.#read(text, "PredictionRun.fromJSON");
  }

  static #read(text: string, where: string): PredictionRun {
    let v: PredictionRunFile;
    try {
      v = readArtifact(text, ["prediction"]).items[0]!.value as PredictionRunFile;
    } catch (err) {
      throw new UnsupportedFormatError(`${where}: ${(err as Error).message}`, {});
    }
    if (v.format !== "spinoml-prediction-run") throw new UnsupportedFormatError(`${where}: this file is not a prediction run.`, {});
    return new PredictionRun(v);
  }

  get dataset(): { name: string; fingerprint: string } {
    return { ...this.#file.dataset };
  }
  get createdAt(): string {
    return this.#file.createdAt;
  }
  /** The models of the run, ready to predict again. */
  async models(): Promise<TrainedModel[]> {
    return Promise.all(this.#file.models.map(async (m) => new TrainedModel(await parseModelFile(JSON.stringify(m)))));
  }
  /** Each model's label, predictions (with their labels), probabilities and metrics. */
  get outputs(): Array<{ model: string; rowIds: string[]; predictions: Array<number | string>; proba: number[][] | null; classLabels: string[] | null; metrics: unknown }> {
    return this.#file.models.map((_m, i) => {
      const o = this.#file.outputs[i]?.output ?? null;
      const set = o?.sets[0];
      const labels = o?.labels ?? null;
      return {
        model: this.#file.outputs[i]?.model ?? `model ${i + 1}`,
        rowIds: set ? [...set.rowIds] : [],
        predictions: set ? set.predictions.map((p) => (labels ? (labels[p] ?? String(p)) : p)) : [],
        proba: set?.proba ? rowsOf(set.proba, set.rowIds.length) : null,
        classLabels: labels ? [...labels] : null,
        metrics: this.#file.metrics[i]?.metrics ? JSON.parse(JSON.stringify(this.#file.metrics[i]!.metrics)) : null,
      };
    });
  }
  /** The comparison of the models stored with the run. */
  get comparison(): unknown[] {
    return JSON.parse(JSON.stringify(this.#file.comparison ?? [])) as unknown[];
  }
  /** The run file (internal: charts draw its outputs). */
  static fileOf(r: PredictionRun): PredictionRunFile {
    return r.#file;
  }

  toJSON(): PredictionRunFile {
    return JSON.parse(JSON.stringify(this.#file)) as PredictionRunFile;
  }
  /** Write the prediction run file (`PredictionRun.load` reads it). `.json` is added without an extension. */
  async save(file: string): Promise<string> {
    return save(file, ".json", JSON.stringify(this.#file, null, 2));
  }
}

shownAs(PredictionRun, (run) => `PredictionRun on “${run.dataset.name}”: ${run.outputs.map((output) => output.model).join(", ")}`);

export { isClassificationTask };
