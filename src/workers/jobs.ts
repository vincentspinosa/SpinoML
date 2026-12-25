/**
 * Worker-side job registry (UI plan U3.1). A job is one engine call run in the worker. Datasets
 * travel once per worker (cached by fingerprint) and are referenced in payloads as
 * `{ $dataset: fingerprint }`. Progress is reported through `progress(...)`.
 */
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { runLeakSafeSession, type SessionConfig } from "../training/session";
import { runLeakSafeCv } from "../experiments/cv-run";
import type { CvConfig } from "../experiments/cv-run";
import { runHyperparameterSearch } from "../search/run";
import type { SearchConfig } from "../search/types";
import { batchPredictDataset } from "../predictions/batch";
import type { SpinomlModelFile } from "../models/bundle";
import { runExperiment, type ExperimentConfig, type ExperimentInput } from "../evaluation/protocol";
import { CancelledError } from "../core/progress";
import { createResumeSession, type TrainingCheckpoint } from "../engine/mlp-checkpoint";
import { runModels } from "../app-core/predict";
import { runSearch, type SearchConfig as SearchConfig2 } from "../search/experiment-search";
import { runPipeline } from "../pipeline/executor";
import type { Pipeline } from "../pipeline/spec";
import type { RoleMap } from "../workspace/roles";
import { runImport, type ImportDraftSettings, type NumericChoices, type TypeOverride } from "../app-core/import";
import "../models/specs";
import "../pipeline/ops";
import "../metrics/specs";

export interface JobProgress {
  stage?: string;
  /** Loss history so far (MLP training): the live loss curve. */
  loss?: number[];
  /** Training checkpoint at the last chunk boundary (pause / resume; jobs asked for one). */
  checkpoint?: unknown;
  done?: number;
  total?: number;
  label?: string;
}

export interface JobContext {
  progress(p: JobProgress): void;
  /** Cooperative check (cancel normally terminates the worker; this covers future pause points). */
  isCancelled(): boolean;
}

type Handler = (ex: EngineExports, payload: never, ctx: JobContext) => unknown | Promise<unknown>;

export const JOBS: Record<string, Handler> = {
  // Predict (UI plan U9 / MVP M4): every model on the same rows, one step per model.
  "predict.models": ((ex: EngineExports, p: { dataset: CanonicalDataset; models: Array<{ file: SpinomlModelFile; label: string; threshold?: number }>; metricRowIds?: readonly string[] }, ctx: JobContext) =>
    runModels(ex, p, (done, label) => ctx.progress({ stage: "model", done, total: p.models.length, label }))) as Handler,
  // Script builder (UI plan U7): the whole script as one job, with per-step progress.
  "pipeline.run": ((ex: EngineExports, p: { input: CanonicalDataset; roles: RoleMap; pipeline: Pipeline; others: Record<string, CanonicalDataset>; keep: boolean; untilStep?: number }, ctx: JobContext) =>
    runPipeline(ex, p.input, p.roles, p.pipeline, {
      datasets: new Map(Object.entries(p.others)),
      keepStepOutputs: p.keep,
      ...(p.untilStep !== undefined ? { untilStep: p.untilStep } : {}),
      isCancelled: () => ctx.isCancelled(),
      onProgress: (q) => ctx.progress({ stage: `Step ${q.stepIndex + 1} of ${q.total}`, done: q.stepIndex, total: q.total, label: q.label }),
    })) as Handler,
  // Import of a large file (UI plan U6, audit 2.13): read, scan and type the whole file off the page.
  "import.run": ((_ex: EngineExports, p: { bytes: Uint8Array; draft: ImportDraftSettings; overrides: Record<string, TypeOverride>; datasetId: string; numeric: NumericChoices }, ctx: JobContext) =>
    runImport(p.bytes, p.draft, p.overrides, p.datasetId, p.numeric, (stage) => ctx.progress({ stage, label: stage === "read" ? "Reading the file" : stage === "types" ? "Checking the column types" : "Done" }))) as Handler,
  "train.session": ((ex: EngineExports, p: { dataset: CanonicalDataset; config: SessionConfig }) => runLeakSafeSession(ex, p.dataset, p.config)) as Handler,
  "experiments.cv": ((ex: EngineExports, p: { dataset: CanonicalDataset; config: CvConfig }) => runLeakSafeCv(ex, p.dataset, p.config)) as Handler,
  "experiments.search": ((ex: EngineExports, p: { dataset: CanonicalDataset; config: SearchConfig }) => runHyperparameterSearch(ex, p.dataset, p.config)) as Handler,
  "predict.batch": ((ex: EngineExports, p: { model: SpinomlModelFile; dataset: CanonicalDataset; options: { truthColumn: string | null } }) =>
    batchPredictDataset(ex, p.model, p.dataset, p.options as never)) as Handler,
  // `checkpoints`: report the training state at chunk boundaries (pause); `resume`: continue from one.
  "experiment.run": ((ex: EngineExports, p: { input: ExperimentInput; config: ExperimentConfig; checkpoints?: boolean; resume?: TrainingCheckpoint | null; checkpointEvery?: number }, ctx: JobContext) => {
    const resume = p.checkpoints || p.resume ? createResumeSession(p.resume ?? null, (cp) => ctx.progress({ stage: "checkpoint", checkpoint: cp }), p.checkpointEvery ?? 0) : null;
    return runExperiment(ex, p.input, p.config, {
      onProgress: (pr) => ctx.progress({ stage: pr.stage, done: pr.done, total: pr.total, ...(pr.label ? { label: pr.label } : {}), ...(pr.loss ? { loss: pr.loss } : {}) }),
      isCancelled: () => ctx.isCancelled(),
      ...(resume ? { resume } : {}),
    });
  }) as Handler,
  // Hyperparameter search on the algorithm registry (Train → Advanced, MVP D9).
  "experiment.search": ((ex: EngineExports, p: { input: ExperimentInput; config: SearchConfig2 }, ctx: JobContext) =>
    runSearch(ex, p.input, p.config, {
      onProgress: (pr) => ctx.progress({ stage: pr.stage, done: pr.done, total: pr.total, ...(pr.label ? { label: pr.label } : {}) }),
      isCancelled: () => ctx.isCancelled(),
    })) as Handler,
};

export { extractDatasets } from "./datasets-wire";

/** Replace `{ $dataset: fp }` references with cached datasets (throws when one is missing). */
export function resolveDatasets(value: unknown, cache: Map<string, CanonicalDataset>): unknown {
  if (Array.isArray(value)) return value.map((v) => resolveDatasets(v, cache));
  if (value && typeof value === "object" && !ArrayBuffer.isView(value)) {
    const o = value as Record<string, unknown>;
    if (typeof o.$dataset === "string" && Object.keys(o).length === 1) {
      const ds = cache.get(o.$dataset);
      if (!ds) throw Object.assign(new Error(`Dataset ${o.$dataset} is not in the worker`), { missingDataset: o.$dataset });
      return ds;
    }
    if (Object.getPrototypeOf(o) !== Object.prototype) return o;
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(o)) out[k] = resolveDatasets(v, cache);
    return out;
  }
  return value;
}

export { CancelledError };
