/**
 * Predict page state (UI plan U9; MVP plan M4.1–M4.4 layout: several models on the same rows).
 * - Models: trained in this session (Train), or model files (JSON / .spinoml, v1 and v2).
 * - Data: any session dataset; a new file goes through the Import page (same detection and
 *   remembered settings) and comes back here.
 * - Each model is checked against the data before running (columns, types; v2 files replay their
 *   fitted preprocessing), then every model runs on the same rows as one job, one step per model.
 * - Results per model: predictions, threshold applied, extrapolation flags, metrics when the
 *   target column is present; downloads. Compare [D9]: every pair of models with the tests of
 *   `compareRuns` and its comparability guard. Each run is recorded in the session [D14].
 */
import { addRecord, saveAuto, saveExplicit, type SessionRecord, type NewRecord } from "../../../registry/store";
import { ARTIFACT_FORMAT_VERSION, type ModelOutputsFile, type PredictionConfigFile, type PredictionRunFile } from "../../../registry/formats";
import { PREDICTION_DEFAULT_KEY, recordUse } from "../../../remembered/store";
import type { ImportedItem } from "../../../registry/navigate";
import { asRun, comparePredictions, type PredictionPair } from "../../../predictions/compare-new-data";
import { toast } from "../../store/notifications";
import { computed, signal } from "@preact/signals";
import { parseModelFile, type SpinomlModelFile } from "../../../models/bundle";
import { buildModelFileV2 } from "../../../evaluation/model-file";
import type { NewDataPrediction } from "../../../predictions/predict";
import { checkPredictSchema } from "../../../predictions/schema";
import { checkInputSchema, type FittedPipeline } from "../../../pipeline/fitted";
import { decidePrep, type PrepDecision } from "../../../pipeline/lineage";
import type { CanonicalDataset } from "../../../dataset/types";
import type { DatasetEntry } from "../../../workspace/workspace";
import { workspace, defaultDatasetId } from "../../store/workspace";
import { wasmExports } from "../../store";
import { submit, EngineUnavailableError, type Job } from "../../jobs";
import { trainedModels } from "../train/state";
import { fileToRun, isBinary, newPredictionsCsv, prepDecisionFor, predictionOutputs, predictionRunFileCore, preprocessingOfFile, runModels, schemaCheck } from "../../../app-core/predict";
export { fileToRun, isBinary, newPredictionsCsv, preprocessingOfFile, runModels, schemaCheck };
import "../../../models/specs";
import "../../../metrics/specs";

export interface PredictModel {
  key: string;
  label: string;
  source: "session" | "file" | "history";
  file: SpinomlModelFile;
  /** Binary classification: probability threshold for the positive class (null = the model's). */
  threshold: number | null;
}

export const models = signal<PredictModel[]>([]);
export const dataDatasetId = signal<string | null>(null);
/** The Import page offers "Back to Predict" after an import started from here. */
export const returnToPredict = signal(false);

let nextKey = 1;

export async function addSessionModel(id: string): Promise<PredictModel> {
  const m = trainedModels.value.find((x) => x.id === id);
  if (!m) throw new Error("This trained model is no longer in the session.");
  const file = await buildModelFileV2(m.result, { inputColumns: m.inputColumns, fittedPipeline: m.preprocessing });
  const pm: PredictModel = { key: `k${nextKey++}`, label: m.label, source: "session", file, threshold: null };
  models.value = [...models.value, pm];
  return pm;
}

export async function addModelFile(name: string, text: string): Promise<PredictModel> {
  const file = await parseModelFile(text);
  const pm: PredictModel = { key: `k${nextKey++}`, label: `${name} (${file.manifest.algorithmId})`, source: "file", file, threshold: null };
  models.value = [...models.value, pm];
  return pm;
}

export function removeModel(key: string): void {
  models.value = models.value.filter((m) => m.key !== key);
}

export function setThreshold(key: string, t: number | null): void {
  models.value = models.value.map((m) => (m.key === key ? { ...m, threshold: t } : m));
}

export interface PredictData {
  entry: DatasetEntry;
  dataset: CanonicalDataset;
}

export const predictData = computed<PredictData | null>(() => {
  const ws = workspace.value;
  const id = dataDatasetId.value && ws.datasets.has(dataDatasetId.value) ? dataDatasetId.value : defaultDatasetId(ws);
  const e = id ? ws.datasets.get(id) : undefined;
  if (!e) return null;
  return { entry: e, dataset: (e.versions.find((v) => v.version === e.activeVersion) ?? e.versions[e.versions.length - 1]!).dataset };
});

// ── The model's preprocessing: replayed once, on data as imported only ─────

/** The user's answer when SpinoML cannot tell whether the data is as imported or already preprocessed. */
export const prepAnswers = signal<Record<string, "apply" | "skip">>({});

const answerKey = (modelKey: string, d: PredictData) => `${modelKey}|${d.entry.id}@${d.dataset.version}`;

export function answerPrep(modelKey: string, mode: "apply" | "skip"): void {
  const d = predictData.value;
  if (!d) return;
  prepAnswers.value = { ...prepAnswers.value, [answerKey(modelKey, d)]: mode };
}

export interface PrepUse {
  decision: PrepDecision;
  /** What is done (null: the user must say). */
  mode: "apply" | "skip" | null;
  /** The user chose it (SpinoML could not tell). */
  answered: boolean;
}

/** Replay the model's preprocessing on these rows, or not (null when the model has none). */
export function prepUse(m: PredictModel, d: PredictData): PrepUse | null {
  const fp = preprocessingOfFile(m.file);
  if (!fp) return null;
  const version = d.entry.versions.find((v) => v.version === d.dataset.version);
  const decision = prepDecisionFor(fp, d.dataset, version?.prep);
  if (decision.mode !== "ask") return { decision, mode: decision.mode, answered: false };
  const a = prepAnswers.value[answerKey(m.key, d)] ?? null;
  return { decision, mode: a, answered: a !== null };
}

export const prepUses = computed(() => {
  const d = predictData.value;
  return new Map(models.value.map((m) => [m.key, d ? prepUse(m, d) : null]));
});

export const checks = computed(() => {
  const d = predictData.value;
  const uses = prepUses.value;
  return new Map(
    models.value.map((m) => {
      const u = uses.get(m.key);
      // No preprocessing in the model: its features as they are; otherwise what was decided (null: not yet).
      return [m.key, d ? schemaCheck(m.file, d.dataset, u ? u.mode : "apply") : null];
    }),
  );
});

export interface ModelRun {
  key: string;
  label: string;
  result: NewDataPrediction | null;
  error: string | null;
}

export interface PredictState {
  status: "running" | "done" | "failed" | "cancelled";
  job: Job<Array<{ result: NewDataPrediction | null; error: string | null }>> | null;
  progress: { done: number; total: number; label: string } | null;
  runs: ModelRun[];
  datasetName: string;
  dataset: CanonicalDataset | null;
  error: string | null;
  /** Compare [D9]: every pair of models that predicted rows with a known target. */
  pairs?: PredictionPair[];
  /** Loaded from a file (not run in this session). */
  importedFrom?: string;
}

export const predictState = signal<PredictState | null>(null);

/** Models that pass the check (the others are listed with the reason and not run). */
export const runnable = computed(() => models.value.filter((m) => checks.value.get(m.key)?.ok));

// ── Prediction configuration (Plan MVP Improvement M7) ───────────────────

/** Seed of the predictions (a configuration input, default 0; no prediction step draws random numbers today). */
export const predictSeed = signal("0");

/** The configuration values that are not bound to data or models (remembered values "Prediction configuration"). */
export function predictionDefaultValues(): Record<string, unknown> {
  return { seed: predictSeed.value };
}
export const SOFTWARE_PREDICTION_DEFAULT: Record<string, unknown> = { seed: "0" };
export function applyPredictionDefault(v: Record<string, unknown>): void {
  if (typeof v.seed === "string") predictSeed.value = v.seed;
}

export async function makePredictions(): Promise<void> {
  const d = predictData.value;
  if (!d) throw new Error("Choose the data to predict.");
  // Once predicted on, the page keeps this dataset (a dataset added later does not replace it).
  dataDatasetId.value ??= d.entry.id;
  if (d.entry.needsFixing) throw new Error(`“${d.entry.name}” needs fixing first (Data › Fix Dataset).`);
  const list = runnable.value;
  if (!list.length) throw new Error("Add at least one model that can read these rows.");
  const payload = { dataset: d.dataset, models: list.map((m) => ({ file: fileToRun(m.file, prepUses.value.get(m.key)?.mode ?? "apply"), label: m.label, ...(m.threshold !== null ? { threshold: m.threshold } : {}) })) };
  // The seed used becomes the default next time (remembered values).
  recordUse(PREDICTION_DEFAULT_KEY, predictionDefaultValues());
  predictState.value = { status: "running", job: null, progress: null, runs: [], datasetName: d.entry.name, dataset: d.dataset, error: null };
  const set = (patch: Partial<PredictState>) => (predictState.value = { ...predictState.value!, ...patch });
  try {
    let out: Array<{ result: NewDataPrediction | null; error: string | null }> | null = null;
    if (typeof Worker !== "undefined") {
      try {
        const job = submit<Array<{ result: NewDataPrediction | null; error: string | null }>>("predict.models", payload, { label: `Predict ${d.entry.name}`, origin: "/predict" });
        set({ job });
        const stop = job.progress.subscribe((p) => p && set({ progress: { done: p.done ?? 0, total: p.total ?? list.length, label: p.label ?? "" } }));
        try {
          out = await job.result;
        } finally {
          stop();
        }
      } catch (err) {
        if (!(err instanceof EngineUnavailableError)) throw err;
      }
    }
    if (!out) {
      const ex = wasmExports();
      if (!ex) throw new Error("The computation engine is not running.");
      out = await runModels(ex, payload, (done, label) => set({ progress: { done, total: list.length, label } }));
    }
    const runs = list.map((m, i) => ({ key: m.key, label: m.label, result: out![i]!.result, error: out![i]!.error }));
    const ex = wasmExports();
    const ok = runs.flatMap((r, i) => (r.result ? [{ label: r.label, file: list[i]!.file, result: r.result }] : []));
    let pairs: PredictionPair[] = [];
    try {
      pairs = ex && ok.filter((m) => m.result.metrics).length > 1 ? comparePredictions(ex, d.dataset, ok) : [];
    } catch (err) {
      pairs = [];
      toast(`Comparison not available: ${(err as Error).message}`, "warning");
    }
    set({ status: "done", job: null, runs, pairs });
    await recordPredictionRun(d, list, runs, pairs);
  } catch (err) {
    const cancelled = (err as Error).name === "JobCancelledError";
    set({ status: cancelled ? "cancelled" : "failed", job: null, error: cancelled ? null : (err as Error).message });
  }
}

export function cancelPredict(): void {
  predictState.value?.job?.cancel();
}


/** Predictions of one model as CSV: row id, prediction, class probabilities, extrapolation flags. */
// ── Session registry [D14] and imports (MVP plan M4.5–M4.6, 2.3) ─────────────────

/** A model's predictions as an outputs file (class ids with their labels, like the training outputs). */
/**
 * One model's outputs on the predicted rows, in the format Visualize Data reads (predictions,
 * probabilities, true values where the data has them). Null when the run or its data is gone.
 */
export function outputsOfRun(runKey: string): { outputs: ModelOutputsFile; model: SpinomlModelFile; label: string } | null {
  const s = predictState.value;
  const r = s?.runs.find((x) => x.key === runKey);
  const m = models.value.find((x) => x.key === runKey);
  const data = s?.dataset ?? predictData.value?.dataset ?? null;
  if (!r?.result || !m || !data) return null;
  return { outputs: predictionOutputs(m.file, r.result, data), model: m.file, label: r.label };
}


/** The prediction run file: the models used, their outputs, metrics and the comparison. */
export function predictionRunFile(d: { entry: { name: string }; dataset: CanonicalDataset }, list: PredictModel[], runs: ModelRun[], pairs: PredictionPair[]): PredictionRunFile {
  const done = runs.flatMap((r, i) => (r.result ? [{ label: r.label, file: list[i]!.file, result: r.result }] : []));
  return predictionRunFileCore({ name: d.entry.name, dataset: d.dataset }, done, pairs);
}

async function recordPredictionRun(d: PredictData, list: PredictModel[], runs: ModelRun[], pairs: PredictionPair[]): Promise<void> {
  const file = predictionRunFile(d, list, runs, pairs);
  if (!file.models.length) return;
  const main = (r: ModelRun) => {
    const m = r.result?.metrics?.metrics.find((x) => x.value !== null);
    return m ? `${m.label} ${Number(m.value).toPrecision(4)}` : "no target";
  };
  const source = { page: "predict", datasetName: d.entry.name, datasetFingerprint: d.dataset.fingerprint };
  try {
    // Sub-elements (§2.1): the outputs, and the performance report when the data has the target.
    const outputs = await addRecord({
      type: "predictionOutputs",
      source,
      title: `Predictions — ${d.entry.name}`,
      facts: [{ label: "Models", value: file.outputs.map((o) => o.model).join(", ") }],
      slots: { outputs: file.outputs },
      how: "auto",
    });
    const withMetrics = file.metrics.filter((m) => m.metrics);
    const report = withMetrics.length
      ? await addRecord({
          type: "performanceReport",
          source,
          title: `Performance — ${d.entry.name}`,
          facts: runs.filter((r) => r.result?.metrics).map((r) => ({ label: r.label, value: main(r) })),
          slots: { metrics: file.metrics, comparison: file.comparison },
          how: "auto",
        })
      : null;
    // The main element: the run, referencing its configuration, outputs and report.
    await addRecord({
      type: "prediction",
      source,
      title: `${file.models.length} model(s) on ${d.entry.name}`,
      facts: runs.filter((r) => r.result).map((r) => ({ label: r.label, value: main(r) })),
      slots: { run: file },
      refs: { predictionOutputs: [outputs.id], ...(report ? { performanceReport: [report.id] } : {}) },
      how: "auto",
    });
  } catch (err) {
    toast(`Not kept in this session: ${(err as Error).message}`, "warning");
  }
}

/** Add the models of a prediction run (those selected), and optionally show its predictions and metrics. */
export async function importPredictionRun(run: PredictionRunFile, selected: readonly number[], withResults: boolean, from: string): Promise<string> {
  const added: PredictModel[] = [];
  for (const i of selected) {
    const mf = run.models[i];
    if (!mf) continue;
    const pm = await addModelFile(run.outputs[i]?.model ?? `model ${i + 1}`, JSON.stringify(mf));
    pm.source = "history";
    if (run.outputs[i]?.model) pm.label = run.outputs[i]!.model;
    added.push(pm);
  }
  if (withResults) {
    // Only when every model is kept: the comparison holds for the whole set (MVP plan 2.3).
    if (selected.length !== run.models.length) throw new Error("Predictions and metrics are imported with every model of the run.");
    const runs: ModelRun[] = run.models.map((_m, i) => {
      const o = run.outputs[i]?.output ?? null;
      const set = o?.sets[0];
      const labels = o?.labels ?? null;
      const result: NewDataPrediction | null = set
        ? {
            rowIds: set.rowIds,
            predictions: set.predictions.map((p) => (labels ? (labels[p] ?? String(p)) : p)),
            ...(set.proba ? { proba: set.proba } : {}),
            ...(labels ? { classLabels: labels } : {}),
            thresholdApplied: null,
            positiveClass: null,
            extrapolation: null,
            metrics: (run.metrics[i]?.metrics as unknown as NewDataPrediction["metrics"]) ?? null,
            warnings: [],
            embeddedPreprocessing: false,
          }
        : null;
      return { key: added[i]?.key ?? `h${i}`, label: run.outputs[i]?.model ?? `model ${i + 1}`, result, error: result ? null : "No outputs stored." };
    });
    predictState.value = { status: "done", job: null, progress: null, runs, datasetName: run.dataset.name, dataset: null, error: null, pairs: (run.comparison as PredictionPair[]) ?? [], importedFrom: from };
  }
  return withResults ? `${added.length} model(s), their predictions and metrics loaded.` : `${added.length} model(s) added.`;
}

/** Trained models from files. */
export async function importPredictItems(items: ImportedItem[], from: string): Promise<string> {
  const notes: string[] = [];
  for (const it of items) {
    if (it.format === "spinoml-model") {
      const pm = await addModelFile(from, JSON.stringify(it.value));
      pm.source = "history";
      notes.push(`Model added: ${pm.label}.`);
    } else if (it.format === "spinoml-prediction-run") {
      const run = it.value as PredictionRunFile;
      notes.push(await importPredictionRun(run, run.models.map((_m, i) => i), true, from));
    }
  }
  if (!notes.length) throw new Error("This file is not a trained SpinoML model.");
  return notes.join(" ");
}
export type { PredictionRunFile as PredictionRunFileT } from "../../../registry/formats";

// ── Work in progress (Plan MVP Improvement §2.5) ────────────────────────────
interface PredictSnapshot {
  models: PredictModel[];
  dataDatasetId: string | null;
  seed?: string;
}
