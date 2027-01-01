/**
 * Messages between the pool (main thread) and a worker thread (worker-host.ts): datasets sent once by
 * fingerprint, `JOBS[kind](ex, payload, ctx)`, progress messages — with a shared cancel flag (an Int32Array on
 * a SharedArrayBuffer, so that a cancel is seen even while the job's code runs without yielding).
 */
import type { PackedDataset } from "../../../src/workers/dataset-pack";
import type { JobProgress } from "../../../src/workers/jobs";

export interface WorkerInit {
  /** [0]: 1 while the running job is asked to stop. */
  cancel: SharedArrayBuffer;
}

/** The first message: the worker's program and the compiled engine. */
export interface WorkerStart {
  source: string;
  engine: WebAssembly.Module;
}

export type ToWorker =
  | { type: "dataset"; dataset: PackedDataset }
  | { type: "dropDatasets"; keep: string[] }
  | { type: "shared"; key: string; value: unknown }
  | { type: "dropShared"; keys: string[] }
  | { type: "job"; id: number; kind: string; payload: unknown };

export type FromWorker =
  | { type: "ready"; identity: string }
  | { type: "initFailed"; causes: string[] }
  | { type: "progress"; id: number; progress: JobProgress }
  | { type: "result"; id: number; result: unknown; memoryBytes: number }
  | { type: "error"; id: number; error: { name: string; message: string; causes?: string[]; missingDataset?: string } };
