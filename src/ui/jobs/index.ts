/**
 * Job layer (UI plan 2.3, U3.2): all heavy engine work runs in ONE dedicated Web Worker (classic
 * Blob worker with the embedded Wasm). `submit(kind, payload)` returns a Job with a progress
 * signal, a result promise and `cancel()`. Cancel terminates the worker and starts a fresh one:
 * immediate and certain; the jobs queued behind it are re-sent to the new worker.
 *
 * Datasets in a payload are sent once per worker (by fingerprint) and replaced by references.
 */
import { WASM_BASE64, WORKER_SOURCE } from "../../distribution/embedded";
import { signal, type Signal } from "@preact/signals";
import type { CanonicalDataset } from "../../dataset/types";
import type { JobProgress } from "../../workers/jobs";
import { extractDatasets } from "../../workers/datasets-wire";

export { extractDatasets };
import type { WorkerRequest, WorkerResponse } from "../../workers/engine-worker";
import { createBlobWorker } from "../../distribution/blob-worker";

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "paused";

export interface Job<T = unknown> {
  id: number;
  kind: string;
  label: string;
  /** Route the job was started from (a toast is shown when it ends elsewhere). */
  origin: string;
  startedAt: number;
  endedAt: Signal<number | null>;
  status: Signal<JobStatus>;
  progress: Signal<JobProgress | null>;
  result: Promise<T>;
  /** Stop the job; "paused" when its state was kept to continue later (MLP training). */
  cancel(as?: "cancelled" | "paused"): void;
}

export class JobCancelledError extends Error {
  constructor(label: string) {
    super(`Cancelled: ${label}`);
    this.name = "JobCancelledError";
  }
}

export class EngineUnavailableError extends Error {
  constructor(public causes: string[]) {
    super(`The computation engine could not start in the background worker: ${causes.join("; ")}`);
    this.name = "EngineUnavailableError";
  }
}

/** Every job of the session (newest last), for the jobs panel. */
export const jobs = signal<Job[]>([]);

interface Pending {
  job: Job;
  kind: string;
  payload: unknown;
  datasets: CanonicalDataset[];
  resolve(v: unknown): void;
  reject(e: unknown): void;
  sent: boolean;
}

export interface WorkerFactory {
  (): Worker;
}


export class JobClient {
  private worker: Worker | null = null;
  private ready: Promise<void> | null = null;
  private nextId = 1;
  private nextMsg = 1_000_000;
  private queue: Pending[] = [];
  private running: Pending | null = null;
  private sentDatasets = new Set<string>();
  private waiters = new Map<number, { resolve(v: unknown): void; reject(e: unknown): void }>();
  /** Worker start failure (Wasm gate on the worker's instantiation). */
  readonly unavailable = signal<string[] | null>(null);

  constructor(private factory: WorkerFactory, private wasmBase64: string) {}

  private start(): Promise<void> {
    if (this.ready) return this.ready;
    const w = this.factory();
    this.worker = w;
    this.sentDatasets = new Set();
    w.onmessage = (ev: MessageEvent<WorkerResponse>) => this.onMessage(ev.data);
    w.onerror = (ev) => this.failAll(new Error(`Background worker error: ${(ev as ErrorEvent).message ?? "unknown"}`));
    this.ready = this.call({ id: 0, type: "init", wasmBase64: this.wasmBase64 }).then(
      () => {
        this.unavailable.value = null;
      },
      (e: unknown) => {
        const causes = (e as { causes?: string[] }).causes ?? [e instanceof Error ? e.message : String(e)];
        this.unavailable.value = causes;
        throw new EngineUnavailableError(causes);
      },
    );
    return this.ready;
  }

  private call(msg: WorkerRequest): Promise<unknown> {
    const id = this.nextMsg++;
    return new Promise((resolve, reject) => {
      this.waiters.set(id, { resolve, reject });
      this.worker!.postMessage({ ...msg, id });
    });
  }

  private onMessage(msg: WorkerResponse): void {
    if ("progress" in msg) {
      if (this.running && this.running.job.id === msg.id) this.running.job.progress.value = msg.progress;
      return;
    }
    const w = this.waiters.get(msg.id);
    if (w) {
      this.waiters.delete(msg.id);
      if (msg.ok) w.resolve(msg.result);
      else w.reject(Object.assign(new Error(msg.error), msg.causes ? { causes: msg.causes } : {}));
      return;
    }
    const p = this.running;
    if (!p || p.job.id !== msg.id) return;
    this.running = null;
    if (msg.ok) {
      p.job.status.value = "done";
      p.job.endedAt.value = Date.now();
      p.resolve(msg.result);
    } else {
      p.job.status.value = msg.cancelled ? "cancelled" : "failed";
      p.job.endedAt.value = Date.now();
      p.reject(msg.cancelled ? new JobCancelledError(p.job.label) : new Error(msg.error));
    }
    void this.pump();
  }

  private failAll(e: Error): void {
    const all = [...(this.running ? [this.running] : []), ...this.queue];
    this.running = null;
    this.queue = [];
    for (const p of all) {
      p.job.status.value = "failed";
      p.job.endedAt.value = Date.now();
      p.reject(e);
    }
    for (const w of this.waiters.values()) w.reject(e);
    this.waiters.clear();
    this.respawn();
  }

  private respawn(): void {
    this.worker?.terminate();
    this.worker = null;
    this.ready = null;
    this.sentDatasets = new Set();
    for (const w of this.waiters.values()) w.reject(new Error("Background worker restarted"));
    this.waiters.clear();
  }

  private async pump(): Promise<void> {
    if (this.running || !this.queue.length) return;
    const p = this.queue.shift()!;
    this.running = p;
    try {
      await this.start();
      for (const ds of p.datasets) {
        if (this.sentDatasets.has(ds.fingerprint)) continue;
        await this.call({ id: 0, type: "dataset", dataset: ds });
        this.sentDatasets.add(ds.fingerprint);
      }
      if (this.running !== p) return; // cancelled while datasets were sent
      p.job.status.value = "running";
      p.sent = true;
      this.worker!.postMessage({ id: p.job.id, type: "job", kind: p.kind, payload: p.payload } satisfies WorkerRequest);
    } catch (e) {
      if (this.running === p) this.running = null;
      if (p.job.status.value === "cancelled") {
        void this.pump();
        return;
      }
      p.job.status.value = "failed";
      p.job.endedAt.value = Date.now();
      p.reject(e);
      if (e instanceof EngineUnavailableError) {
        // Same cause for everything queued: fail them now rather than one by one.
        const rest = this.queue;
        this.queue = [];
        for (const q of rest) {
          q.job.status.value = "failed";
          q.job.endedAt.value = Date.now();
          q.reject(e);
        }
        this.ready = null;
        this.worker?.terminate();
        this.worker = null;
        return;
      }
      void this.pump();
    }
  }

  submit<T>(kind: string, payload: unknown, opts: { label?: string; origin?: string } = {}): Job<T> {
    const id = this.nextId++;
    const { payload: wire, datasets } = extractDatasets(payload);
    let resolve!: (v: unknown) => void;
    let reject!: (e: unknown) => void;
    const result = new Promise<T>((res, rej) => {
      resolve = res as (v: unknown) => void;
      reject = rej;
    });
    const job: Job<T> = {
      id,
      kind,
      label: opts.label ?? kind,
      origin: opts.origin ?? "",
      startedAt: Date.now(),
      endedAt: signal(null),
      status: signal<JobStatus>("queued"),
      progress: signal<JobProgress | null>(null),
      result,
      cancel: (as?: "cancelled" | "paused") => this.cancel(id, as),
    };
    const p: Pending = { job: job as Job, kind, payload: wire, datasets: [...datasets.values()], resolve, reject, sent: false };
    this.queue.push(p);
    // The list keeps running jobs and those that ended in the last minute (the panel shows a few seconds).
    const cutoff = Date.now() - 60_000;
    jobs.value = [...jobs.value.filter((j) => j.endedAt.value === null || j.endedAt.value > cutoff), job as Job];
    void this.pump();
    return job;
  }

  cancel(id: number, as: "cancelled" | "paused" = "cancelled"): void {
    const queued = this.queue.findIndex((p) => p.job.id === id);
    if (queued >= 0) {
      const [p] = this.queue.splice(queued, 1);
      p!.job.status.value = as;
      p!.job.endedAt.value = Date.now();
      p!.reject(new JobCancelledError(p!.job.label));
      return;
    }
    const p = this.running;
    if (!p || p.job.id !== id) return;
    this.running = null;
    p.job.status.value = as;
    p.job.endedAt.value = Date.now();
    p.reject(new JobCancelledError(p.job.label));
    // Terminate and respawn: the queued jobs go to the fresh worker (their datasets are re-sent).
    this.respawn();
    void this.pump();
  }

  /** Free the worker's dataset cache except these fingerprints. */
  async dropDatasets(keep: string[]): Promise<void> {
    if (!this.worker) return;
    await this.call({ id: 0, type: "dropDatasets", keep });
    this.sentDatasets = new Set([...this.sentDatasets].filter((f) => keep.includes(f)));
  }

  terminate(): void {
    this.failAll(new Error("Job layer stopped"));
  }
}

let client: JobClient | null = null;

/** The application's job client (one worker for the whole app). */
export function jobClient(): JobClient {
  if (!client) client = new JobClient(() => createBlobWorker(WORKER_SOURCE), WASM_BASE64);
  return client;
}

/** Test hook: use another worker factory. */
export function setJobClient(c: JobClient | null): void {
  client = c;
}

export function submit<T>(kind: string, payload: unknown, opts: { label?: string; origin?: string } = {}): Job<T> {
  return jobClient().submit<T>(kind, payload, opts);
}
