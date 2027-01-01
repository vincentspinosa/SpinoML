/**
 * Worker-side job registry. A job is one engine call run in the worker. Datasets
 * travel once per worker (cached by fingerprint) and are referenced in payloads as
 * `{ $dataset: fingerprint }`. Progress is reported through `progress(...)`.
 */
import { packRead, packRun } from "./dataset-pack";
import { readTable, type ReadingOptions } from "../workflow/import";
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { SpinomlModelFile } from "../models/bundle";
import { runExperiment, type ExperimentConfig, type ExperimentInput } from "../evaluation/protocol";
import { CancelledError } from "../core/progress";
import { createResumeSession, type TrainingCheckpoint } from "../engine/mlp-checkpoint";
import { runModels } from "../workflow/predict";
import { runSearch, type SearchConfig as SearchConfig2 } from "../search/experiment-search";
import { runPipeline } from "../pipeline/executor";
import type { Pipeline } from "../pipeline/spec";
import type { RoleMap } from "../dataset/roles";
import "../models/specs";
import "../pipeline/ops";
import "../metrics/specs";

export interface JobProgress {
  stage?: string;
  /** Loss history so far (MLP training). */
  loss?: number[];
  /** Training checkpoint at the last chunk boundary (pause / resume; jobs asked for one). */
  checkpoint?: unknown;
  done?: number;
  total?: number;
  label?: string;
}

export interface JobContext {
  progress(p: JobProgress): void;
  /** Cooperative check: long work stops at the next one. */
  isCancelled(): boolean;
}

type Handler = (ex: EngineExports, payload: never, ctx: JobContext) => unknown | Promise<unknown>;

export const JOBS: Record<string, Handler> = {
  // A large file, in a thread of its own: its cells stay there. `room`: the bytes that the program can still hold.
  "table.read": (async (_ex: EngineExports, p: { bytes: Uint8Array; options: ReadingOptions; id: string; room: number }) => packRead(await readTable(p.bytes, p.options, p.id), p.room)) as Handler,
  // A prediction: every model on the same rows, one step per model.
  "predict.models": ((ex: EngineExports, p: { dataset: CanonicalDataset; models: Array<{ file: SpinomlModelFile; label: string; threshold?: number }>; metricRowIds?: readonly string[]; skip?: { metrics?: boolean; extrapolation?: boolean } }, ctx: JobContext) =>
    runModels(ex, p, (done, label) => ctx.progress({ stage: "model", done, total: p.models.length, label }))) as Handler,
  // The whole script as one job, with per-step progress.
  "pipeline.run": ((ex: EngineExports, p: { input: CanonicalDataset; roles: RoleMap; pipeline: Pipeline; others: Record<string, CanonicalDataset>; keep: boolean; untilStep?: number; names?: Record<string, string>; otherRoles?: Record<string, RoleMap> }, ctx: JobContext) =>
    runPipeline(ex, p.input, p.roles, p.pipeline, {
      datasets: new Map(Object.entries(p.others)),
      ...(p.names ? { names: new Map(Object.entries(p.names)) } : {}),
      ...(p.otherRoles ? { datasetRoles: new Map(Object.entries(p.otherRoles)) } : {}),
      keepStepOutputs: p.keep,
      ...(p.untilStep !== undefined ? { untilStep: p.untilStep } : {}),
      isCancelled: () => ctx.isCancelled(),
      onProgress: (q) => ctx.progress({ stage: `Step ${q.stepIndex + 1} of ${q.total}`, done: q.stepIndex, total: q.total, label: q.label }),
    }).then((run) => packRun(run, [p.input, ...Object.values(p.others)]))) as Handler,
  // `checkpoints`: report the training state at chunk boundaries (pause); `resume`: continue from one.
  "experiment.run": ((ex: EngineExports, p: { input: ExperimentInput; config: ExperimentConfig; checkpoints?: boolean; resume?: TrainingCheckpoint | null; checkpointEvery?: number }, ctx: JobContext) => {
    const resume = p.checkpoints || p.resume ? createResumeSession(p.resume ?? null, (cp) => ctx.progress({ stage: "checkpoint", checkpoint: cp }), p.checkpointEvery ?? 0) : null;
    return runExperiment(ex, p.input, p.config, {
      onProgress: (pr) => ctx.progress({ stage: pr.stage, done: pr.done, total: pr.total, ...(pr.label ? { label: pr.label } : {}), ...(pr.loss ? { loss: pr.loss } : {}) }),
      isCancelled: () => ctx.isCancelled(),
      ...(resume ? { resume } : {}),
    });
  }) as Handler,
  // Hyperparameter search on the algorithm registry.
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
