/**
 * Blob-worker entry for scientific work off the main thread (F-31, D-01).
 * Receives embedded Wasm bytes; never fetches relative module URLs.
 *
 * UI plan U3.1: besides the original kernel messages it runs jobs (`type: "job"`, see jobs.ts),
 * keeps a cache of datasets by fingerprint, and reports progress (`{ id, progress }`).
 * `attachWorker` holds all state per scope, so tests can run it in-process.
 */

import { instantiateEngine } from "../engine/load";
import * as api from "../engine/api";
import type { EngineExports } from "../engine/types";
import type { CanonicalDataset } from "../dataset/types";
import { JOBS, resolveDatasets, type JobProgress } from "./jobs";

export type WorkerRequest =
  | { id: number; type: "init"; wasmBase64: string }
  | { id: number; type: "neumaierSum"; values: number[] }
  | { id: number; type: "matmul"; a: number[]; m: number; k: number; b: number[]; n: number }
  | { id: number; type: "prngSequence"; seed: string; stream: "split" | "sample" | "model"; count: number }
  | { id: number; type: "dataset"; dataset: CanonicalDataset }
  | { id: number; type: "dropDatasets"; keep: string[] }
  | { id: number; type: "job"; kind: string; payload: unknown };

export type WorkerResponse =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string; causes?: string[] | undefined; missingDataset?: string; cancelled?: boolean }
  | { id: number; progress: JobProgress };

export interface WorkerScopeLike {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: WorkerResponse) => void;
}

type Instantiate = typeof instantiateEngine;

export function attachWorker(scope: WorkerScopeLike, instantiate: Instantiate = instantiateEngine): void {
  /** Datasets sent by the page, by fingerprint (each version travels once per worker). */
  const datasets = new Map<string, CanonicalDataset>();
  let exportsRef: EngineExports | null = null;
  let queue: Promise<void> = Promise.resolve();

  async function ensureEngine(wasmBase64: string): Promise<EngineExports> {
    if (exportsRef) return exportsRef;
    const binary = Uint8Array.from(atob(wasmBase64), (c) => c.charCodeAt(0));
    const status = await instantiate(binary);
    if (!status.ok) throw Object.assign(new Error("Wasm init failed"), { causes: status.causes });
    exportsRef = status.exports;
    return exportsRef;
  }

  async function handle(msg: WorkerRequest): Promise<void> {
    try {
      if (msg.type === "init") {
        await ensureEngine(msg.wasmBase64);
        scope.postMessage({ id: msg.id, ok: true, result: { ready: true } });
        return;
      }
      if (msg.type === "dataset") {
        datasets.set(msg.dataset.fingerprint, msg.dataset);
        scope.postMessage({ id: msg.id, ok: true, result: { cached: datasets.size } });
        return;
      }
      if (msg.type === "dropDatasets") {
        const keep = new Set(msg.keep);
        for (const fp of [...datasets.keys()]) if (!keep.has(fp)) datasets.delete(fp);
        scope.postMessage({ id: msg.id, ok: true, result: { cached: datasets.size } });
        return;
      }
      if (!exportsRef) throw new Error("Worker engine not initialized");
      if (msg.type === "job") {
        const handler = JOBS[msg.kind];
        if (!handler) throw new Error(`Unknown job kind "${msg.kind}"`);
        const payload = resolveDatasets(msg.payload, datasets);
        const result = await handler(exportsRef, payload as never, {
          progress: (p) => scope.postMessage({ id: msg.id, progress: p }),
          isCancelled: () => false,
        });
        scope.postMessage({ id: msg.id, ok: true, result });
        return;
      }
      if (msg.type === "neumaierSum") {
        scope.postMessage({ id: msg.id, ok: true, result: api.neumaierSum(exportsRef, msg.values) });
        return;
      }
      if (msg.type === "matmul") {
        scope.postMessage({ id: msg.id, ok: true, result: api.matmul(exportsRef, msg.a, msg.m, msg.k, msg.b, msg.n) });
        return;
      }
      if (msg.type === "prngSequence") {
        api.seedPrng(exportsRef, BigInt(msg.seed));
        api.selectStream(exportsRef, msg.stream);
        const values: number[] = [];
        for (let i = 0; i < msg.count; i++) values.push(api.nextF64(exportsRef));
        scope.postMessage({ id: msg.id, ok: true, result: values });
        return;
      }
      const _exhaustive: never = msg;
      scope.postMessage({ id: (_exhaustive as WorkerRequest).id, ok: false, error: "Unknown worker message type" });
    } catch (err) {
      const causes = err && typeof err === "object" && "causes" in err ? (err as { causes?: string[] }).causes : undefined;
      const missing = err && typeof err === "object" && "missingDataset" in err ? String((err as { missingDataset: unknown }).missingDataset) : undefined;
      const cancelled = !!(err && typeof err === "object" && (err as { name?: string }).name === "CancelledError");
      scope.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
        ...(causes ? { causes } : {}),
        ...(missing ? { missingDataset: missing } : {}),
        ...(cancelled ? { cancelled } : {}),
      });
    }
  }

  scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
    const msg = event.data;
    queue = queue.then(() => handle(msg));
  };
}

// In a real worker `self` is the worker scope (no `document`); in tests the module is imported without attaching.
declare const WorkerGlobalScope: unknown;
if (typeof self !== "undefined" && typeof WorkerGlobalScope !== "undefined") attachWorker(self as unknown as WorkerScopeLike);
