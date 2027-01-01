/**
 * Worker pool: N worker threads, each with its own engine,
 * a FIFO queue, one job per worker at a time. A dataset travels to a worker once (by fingerprint).
 * - Cooperative cancel: the job's `isCancelled` becomes true (it stops at its next check).
 * - Force cancel: the worker is terminated and replaced.
 * - A worker that crashes is replaced, and its job fails with EngineError.
 * - Each job's Wasm buffers are released at its end (arena scope, worker-host.ts), but Wasm memory
 *   never shrinks: a worker whose engine has grown large is replaced after its job, and so is one
 *   that ran `maxJobsPerWorker` jobs, when that is set.
 * Idle workers do not keep the process alive.
 */
import { Worker } from "node:worker_threads";
import type { CanonicalDataset } from "../../../src/dataset/types";
import type { JobProgress } from "../../../src/workers/jobs";
import { extractDatasets } from "../../../src/workers/datasets-wire";
import { packer } from "../../../src/workers/dataset-pack";
import { CancelledError, EngineError, SpinoMLError } from "../internal/errors";
import { engineModule, readRuntimeFile, runtimeFiles } from "./engine";
import { datasetNames, sharedKey, whenFreed } from "./shared";
import { computationTooLarge, engineTooSmall, isEngineFull, isMemoryError, notEnoughMemory } from "./memory";
import { learnNewObjects, memoryLeft } from "../../../src/core/room";
import type { FromWorker, ToWorker, WorkerInit, WorkerStart } from "./protocol";

/**
 * The worker thread's entry is a text, not a file: a bundler has nothing to follow or copy. It
 * waits for the program and the compiled engine, then runs the program.
 */
const BOOTSTRAP = `const { parentPort } = require("node:worker_threads");
parentPort.once("message", (start) => {
  require("node:vm").compileFunction(start.source, ["require", "spinomlStart"], { filename: "spinoml-worker.cjs", importModuleDynamically: undefined })(require, start);
});`;

async function workerStart(): Promise<WorkerStart> {
  const source = runtimeFiles.workerPath ? new TextDecoder().decode(await readRuntimeFile(runtimeFiles.workerPath, "worker program")) : (await import("../embedded/worker")).workerSource();
  return { source, engine: await engineModule() };
}

/**
 * The part of a thread's memory for the objects that were just made, in MB. With the 192 of Node.js 24, more objects
 * than the 16 MB that Node.js tolerates above the limit can pass it at once: the whole program would stop, and not
 * only the thread.
 */
const NEW_OBJECTS_MB = 48;

/** Asks Node.js once for the size of this part in the program itself: a thread without a setting has the same. */
let asked = false;
function askNewObjects(): void {
  if (asked) return;
  asked = true;
  const thread = new Worker("", { eval: true, execArgv: [] });
  thread.once("online", () => learnNewObjects(thread.resourceLimits ?? {}));
  thread.on("error", () => {});
  thread.unref();
}

export interface PoolOptions {
  workers: number;
  /** null: no limit. */
  maxJobsPerWorker: number | null;
  /** The memory that the lists of a worker may take, in bytes (without it: the limit of Node.js). */
  memory?: number;
}

export interface SubmitOptions {
  onProgress?: (p: JobProgress) => void;
  signal?: AbortSignal;
  /** Objects the payload names with `{ $shared: key }`: each is sent to a worker once. */
  shared?: ReadonlyMap<string, unknown>;
  /** The payload's datasets are used once: they travel with the job, and the worker does not keep them. */
  inline?: boolean;
  /** The name of the data, for the errors (without it: the one of the first dataset). */
  name?: string;
}

/** What a worker keeps: the last datasets and models it used. */
const KEPT_DATASETS = 8;
const KEPT_MODELS = 8;
/** A dataset of so few cells, as in most predictions, is sent as it is: the compact form would take longer to make. */
const FEW_CELLS = 8192;
/** A worker whose engine holds more memory than this after a job is replaced (Wasm memory never shrinks). */
const MAX_IDLE_ENGINE_BYTES = 256 * 1024 * 1024;

export interface JobHandle<T> {
  readonly promise: Promise<T>;
  /** Cooperative by default; `force` terminates the worker running it. */
  cancel(options?: { force?: boolean }): void;
}

export interface PoolStats {
  workers: number;
  started: number;
  recycled: number;
  replacedAfterCrash: number;
  datasetsSent: number;
  modelsSent: number;
  completed: number;
}

interface Job {
  id: number;
  kind: string;
  payload: unknown;
  datasets: Map<string, CanonicalDataset>;
  options: SubmitOptions;
  resolve(v: unknown): void;
  reject(e: unknown): void;
  slot: Slot | null;
  done: boolean;
  cancelRequested: boolean;
}

interface Slot {
  worker: Worker;
  ready: Promise<void>;
  flag: Int32Array;
  sent: Set<string>;
  /** Models it holds (runtime/shared.ts), the last used at the end. */
  models: Set<string>;
  jobs: number;
  job: Job | null;
  /** Terminated by the pool (recycle, force cancel, close): its exit is not a crash. */
  retired: boolean;
  /** Its engine started (a worker that fails before is not started again: the cause would repeat). */
  started: boolean;
  fail(err: unknown): void;
}

/** The name of the data of a job. */
function nameOf(job: Job): string {
  const [first] = job.datasets.values();
  return job.options.name ?? (first ? datasetNames.get(first) ?? first.id : "rows");
}

/** The job's error, as the package reports it. */
function jobError(e: Extract<FromWorker, { type: "error" }>["error"], job: Job): Error {
  if (isMemoryError(e)) return computationTooLarge(nameOf(job), new Error(e.message));
  if (isEngineFull(e.message)) return engineTooSmall(nameOf(job), new Error(e.message));
  if (/CancelledError$/.test(e.name)) return new CancelledError(e.message || "Cancelled.");
  if (e.causes) return new EngineError(e.message, { causes: e.causes });
  const err = new Error(e.message);
  err.name = e.name;
  return err;
}

export class Pool {
  private slots: Slot[] = [];
  private queue: Job[] = [];
  private nextId = 1;
  private closed = false;
  private readonly start: Promise<WorkerStart>;
  private readonly stopWatching: () => void;
  /** The datasets that were sent and that the program still uses: key (runtime/shared.ts) → fingerprint. */
  private readonly inUse = new Map<string, string>();
  readonly stats: PoolStats;

  constructor(readonly options: PoolOptions) {
    askNewObjects();
    this.stopWatching = whenFreed((key) => {
      for (const s of this.slots) if (s.models.delete(key)) s.worker.postMessage({ type: "dropShared", keys: [key] } satisfies ToWorker);
      const fp = this.inUse.get(key);
      if (fp === undefined) return;
      this.inUse.delete(key);
      // The same file loaded twice: two datasets, one fingerprint.
      if ([...this.inUse.values()].includes(fp)) return;
      for (const s of this.slots) if (s.sent.delete(fp)) s.worker.postMessage({ type: "dropDatasets", keep: [...s.sent] } satisfies ToWorker);
    });
    this.start = workerStart();
    this.start.catch(() => {});
    this.stats = { workers: options.workers, started: 0, recycled: 0, replacedAfterCrash: 0, datasetsSent: 0, modelsSent: 0, completed: 0 };
    for (let i = 0; i < options.workers; i++) this.slots.push(this.spawn());
  }

  /** Resolves when every worker's engine is running (rejects with EngineError if one cannot start). */
  async ready(): Promise<void> {
    await Promise.all(this.slots.map((s) => s.ready));
  }

  private spawn(): Slot {
    const shared = new SharedArrayBuffer(4);
    // No option of the process: some (--expose-gc, --max-old-space-size…) make a worker thread fail to start.
    const worker = new Worker(BOOTSTRAP, { eval: true, workerData: { cancel: shared } satisfies WorkerInit, execArgv: [], resourceLimits: { maxYoungGenerationSizeMb: NEW_OBJECTS_MB, ...(this.options.memory ? { maxOldGenerationSizeMb: Math.floor(this.options.memory / 1048576) } : {}) } });
    this.stats.started++;
    let readyResolve!: () => void;
    let readyReject!: (e: unknown) => void;
    const ready = new Promise<void>((res, rej) => {
      readyResolve = res;
      readyReject = rej;
    });
    ready.catch(() => {});
    const slot: Slot = { worker, ready, flag: new Int32Array(shared), sent: new Set(), models: new Set(), jobs: 0, job: null, retired: false, started: false, fail: readyReject };
    worker.on("message", (m: FromWorker) => {
      if (m.type === "ready") {
        slot.started = true;
        // A starting worker keeps the process alive (something awaits it); an idle one does not.
        // (Unref'd only now: adding the "message" listener above refs the worker's port again.)
        if (!slot.job) worker.unref();
        readyResolve();
        this.pump();
      } else if (m.type === "initFailed") {
        worker.unref();
        readyReject(new EngineError("The computation engine could not start in a worker thread.", { causes: m.causes }));
        this.failQueue(new EngineError("The computation engine could not start in a worker thread.", { causes: m.causes }));
      } else this.onJobMessage(slot, m);
    });
    this.start.then(
      (start) => worker.postMessage(start),
      (err: unknown) => {
        if (!slot.retired) this.onCrash(slot, err);
      },
    );
    worker.on("error", (err) => this.onCrash(slot, err));
    worker.on("exit", (code) => {
      if (!slot.retired) this.onCrash(slot, new Error(`The worker thread stopped (exit code ${code}).`));
    });
    return slot;
  }

  private onJobMessage(slot: Slot, m: Exclude<FromWorker, { type: "ready" } | { type: "initFailed" }>): void {
    const job = slot.job;
    if (m.type === "large") {
      const left = memoryLeft(m.bytes);
      const ok = job?.id === m.id && left >= m.bytes;
      slot.worker.postMessage({ type: "room", id: m.id, ok } satisfies ToWorker);
      if (job?.id === m.id && !ok) this.finish(slot, job, { ok: false, error: notEnoughMemory(nameOf(job), m.bytes, left, job.kind === "table.read" ? {} : { what: "The result of the computation on the dataset" }) });
      return;
    }
    if (!job || job.id !== m.id) return;
    if (m.type === "progress") {
      try {
        job.options.onProgress?.(m.progress);
      } catch {
        // A failing progress callback does not stop the job.
      }
      return;
    }
    if (m.type === "error" && m.error.missingDataset && !job.cancelRequested) {
      // The worker lost a dataset (it is never dropped while a job is queued): send it again once.
      slot.sent.delete(m.error.missingDataset);
      this.send(slot, job);
      return;
    }
    this.finish(slot, job, m.type === "result" ? { ok: true, value: m.result } : { ok: false, error: jobError(m.error, job) }, m.type === "result" ? m.memoryBytes : 0);
  }

  private finish(slot: Slot, job: Job, outcome: { ok: true; value: unknown } | { ok: false; error: unknown }, memoryBytes = 0): void {
    if (job.done) return;
    job.done = true;
    slot.job = null;
    slot.jobs++;
    this.stats.completed++;
    Atomics.store(slot.flag, 0, 0);
    if (outcome.ok) job.resolve(outcome.value);
    else job.reject(outcome.error);
    const max = this.options.maxJobsPerWorker;
    if ((max !== null && slot.jobs >= max) || memoryBytes > MAX_IDLE_ENGINE_BYTES) this.replace(slot, "recycled");
    else slot.worker.unref();
    this.pump();
  }

  private onCrash(slot: Slot, err: unknown): void {
    if (slot.retired) return;
    if (!slot.started) {
      // The worker could not even start (missing file, broken install): report it, do not loop.
      slot.retired = true;
      this.slots.splice(this.slots.indexOf(slot), 1);
      const e = err instanceof EngineError ? err : new EngineError(`A worker thread could not start: ${(err as Error)?.message ?? String(err)}`, { causes: [String((err as Error)?.message ?? err)] }, { cause: err });
      slot.fail(e);
      const job = slot.job;
      slot.job = null;
      if (job && !job.done) {
        job.done = true;
        job.reject(e);
      }
      if (!this.slots.length) this.failQueue(e);
      void slot.worker.terminate();
      return;
    }
    const job = slot.job;
    this.replace(slot, "replacedAfterCrash");
    if (job && !job.done) {
      job.done = true;
      if (isMemoryError(err)) job.reject(computationTooLarge(nameOf(job), err));
      else job.reject(new EngineError(`The computation stopped unexpectedly: ${(err as Error)?.message ?? String(err)}`, { causes: [String((err as Error)?.message ?? err)] }, { cause: err }));
    }
    this.pump();
  }

  /** Terminate a worker and put a new one in its place. */
  private replace(slot: Slot, why: "recycled" | "replacedAfterCrash" | null): void {
    slot.retired = true;
    slot.job = null;
    void slot.worker.terminate();
    const i = this.slots.indexOf(slot);
    if (i < 0) return;
    if (why) this.stats[why]++;
    if (this.closed) this.slots.splice(i, 1);
    else this.slots[i] = this.spawn();
  }

  private failQueue(err: unknown): void {
    for (const job of this.queue.splice(0)) {
      job.done = true;
      job.reject(err);
    }
  }

  submit<T>(kind: string, payload: unknown, options: SubmitOptions = {}): JobHandle<T> {
    if (!this.closed && !this.slots.length) throw new EngineError("No worker thread could start (see the earlier error).", { causes: ["no worker"] });
    if (this.closed) throw new SpinoMLError("CLOSED", "SpinoML.close() was called: no more jobs run (call SpinoML.configure() or any computation to start again).");
    const { payload: wire, datasets } = options.inline ? { payload, datasets: new Map<string, CanonicalDataset>() } : extractDatasets(payload);
    let job!: Job;
    const promise = new Promise<T>((resolve, reject) => {
      job = { id: this.nextId++, kind, payload: wire, datasets, options, resolve: resolve as (v: unknown) => void, reject, slot: null, done: false, cancelRequested: false };
    });
    const cancel = (o: { force?: boolean } = {}) => this.cancel(job, !!o.force);
    const { signal } = options;
    if (signal) {
      const stop = () => cancel();
      if (signal.aborted) queueMicrotask(stop);
      else {
        signal.addEventListener("abort", stop, { once: true });
        // A signal used for many jobs must not keep each of them.
        const off = () => signal.removeEventListener("abort", stop);
        promise.then(off, off);
      }
    }
    this.queue.push(job);
    this.pump();
    return { promise, cancel };
  }

  private cancel(job: Job, force: boolean): void {
    if (job.done) return;
    job.cancelRequested = true;
    const slot = job.slot;
    if (!slot) {
      // Still queued: it never starts.
      this.queue.splice(this.queue.indexOf(job), 1);
      job.done = true;
      job.reject(new CancelledError());
      return;
    }
    if (force) {
      job.done = true;
      this.replace(slot, null);
      job.reject(new CancelledError("Cancelled (the worker running it was stopped)."));
      this.pump();
    } else Atomics.store(slot.flag, 0, 1);
  }

  private send(slot: Slot, job: Job): void {
    for (const [fp, ds] of job.datasets) {
      this.inUse.set(sharedKey(ds), fp);
      // The last used goes to the end.
      if (slot.sent.delete(fp)) {
        slot.sent.add(fp);
        continue;
      }
      slot.worker.postMessage({ type: "dataset", dataset: ds.rowIds.length * ds.columns.length <= FEW_CELLS ? { plain: ds } : packer()(ds) } satisfies ToWorker);
      slot.sent.add(fp);
      this.stats.datasetsSent++;
    }
    if (slot.sent.size > KEPT_DATASETS) {
      for (const fp of [...slot.sent].slice(0, slot.sent.size - KEPT_DATASETS)) if (!job.datasets.has(fp)) slot.sent.delete(fp);
      slot.worker.postMessage({ type: "dropDatasets", keep: [...slot.sent] } satisfies ToWorker);
    }
    for (const [key, value] of job.options.shared ?? []) {
      if (!slot.models.delete(key)) {
        slot.worker.postMessage({ type: "shared", key, value } satisfies ToWorker);
        this.stats.modelsSent++;
      }
      slot.models.add(key);
    }
    if (slot.models.size > KEPT_MODELS) {
      const old = [...slot.models].slice(0, slot.models.size - KEPT_MODELS).filter((k) => !job.options.shared?.has(k));
      for (const k of old) slot.models.delete(k);
      slot.worker.postMessage({ type: "dropShared", keys: old } satisfies ToWorker);
    }
    slot.worker.postMessage({ type: "job", id: job.id, kind: job.kind, payload: job.payload } satisfies ToWorker);
  }

  private pump(): void {
    for (;;) {
      if (!this.queue.length) return;
      const free = this.slots.filter((s) => !s.job && !s.retired);
      if (!free.length) return;
      // A worker that holds the job's datasets already comes first.
      const job = this.queue.shift()!;
      const pick = free.find((s) => [...job.datasets.keys()].every((fp) => s.sent.has(fp)) && [...(job.options.shared?.keys() ?? [])].every((k) => s.models.has(k))) ?? free[0]!;
      job.slot = pick;
      pick.job = job;
      Atomics.store(pick.flag, 0, 0);
      pick.worker.ref();
      pick.ready.then(
        () => {
          if (job.done || pick.job !== job) return;
          this.send(pick, job);
        },
        (err: unknown) => {
          if (job.done) return;
          job.done = true;
          pick.job = null;
          job.reject(err);
        },
      );
    }
  }

  /** Reject queued and running jobs with CancelledError and terminate every worker. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.stopWatching();
    this.failQueue(new CancelledError("SpinoML.close() was called."));
    const slots = this.slots.splice(0);
    await Promise.all(
      slots.map(async (s) => {
        s.retired = true;
        const job = s.job;
        s.job = null;
        if (job && !job.done) {
          job.done = true;
          job.reject(new CancelledError("SpinoML.close() was called."));
        }
        // An idle worker is unref'd: ref it, or the process may exit before \`terminate\` settles
        // (and \`await SpinoML.close()\` would never return).
        s.worker.ref();
        await s.worker.terminate();
      }),
    );
  }

  get isClosed(): boolean {
    return this.closed;
  }

  /** Jobs queued or running. */
  get pending(): number {
    return this.queue.length + this.slots.filter((s) => s.job).length;
  }
}
