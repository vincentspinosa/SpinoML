/**
 * Worker thread entry (SDK Implementation, Step 4 C T2): one engine instance, the website's job
 * table (`JOBS`, src/workers/jobs.ts) and dataset cache by fingerprint, one job at a time. Each job
 * runs in an arena scope of the engine's memory (`withArenaScope`): the Wasm buffers it allocates
 * are released when it ends.
 */
import { parentPort, workerData } from "node:worker_threads";
import { JOBS, resolveDatasets } from "../../../../src/workers/jobs";
import { withArenaScope } from "../../../../src/engine/memory";
import { engineIdentity } from "../../../../src/engine/load";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import type { EngineExports } from "../../../../src/engine/types";
import { loadEngine } from "./engine";
import type { FromWorker, ToWorker, WorkerInit } from "./protocol";

if (!parentPort) throw new Error("worker-host.js runs in a worker thread (the SDK starts it).");
const port = parentPort;
const flag = new Int32Array((workerData as WorkerInit).cancel);
const datasets = new Map<string, CanonicalDataset>();
const post = (m: FromWorker) => port.postMessage(m);
let ex: EngineExports | null = null;
let queue: Promise<void> = Promise.resolve();

function errorOf(err: unknown): Extract<FromWorker, { type: "error" }>["error"] {
  const e = (err && typeof err === "object" ? err : { message: String(err) }) as { name?: string; message?: string; causes?: string[]; missingDataset?: unknown };
  return {
    name: typeof e.name === "string" ? e.name : "Error",
    message: typeof e.message === "string" ? e.message : String(err),
    ...(Array.isArray(e.causes) ? { causes: e.causes.map(String) } : {}),
    ...(e.missingDataset !== undefined ? { missingDataset: String(e.missingDataset) } : {}),
  };
}

async function handle(msg: ToWorker): Promise<void> {
  if (msg.type === "dataset") {
    datasets.set(msg.dataset.fingerprint, msg.dataset);
    return;
  }
  if (msg.type === "dropDatasets") {
    const keep = new Set(msg.keep);
    for (const fp of [...datasets.keys()]) if (!keep.has(fp)) datasets.delete(fp);
    return;
  }
  try {
    if (!ex) throw new Error("The worker's engine is not running.");
    const handler = JOBS[msg.kind];
    if (!handler) throw new Error(`Unknown job kind "${msg.kind}".`);
    const payload = resolveDatasets(msg.payload, datasets);
    const engine = ex;
    const result = await withArenaScope(engine, async () =>
      handler(engine, payload as never, {
        progress: (p) => post({ type: "progress", id: msg.id, progress: p }),
        isCancelled: () => Atomics.load(flag, 0) === 1,
      }),
    );
    post({ type: "result", id: msg.id, result });
  } catch (err) {
    post({ type: "error", id: msg.id, error: errorOf(err) });
  }
}

loadEngine().then(
  (engine) => {
    ex = engine;
    port.on("message", (msg: ToWorker) => {
      queue = queue.then(() => handle(msg));
    });
    post({ type: "ready", identity: engineIdentity(engine) });
  },
  (err: unknown) => post({ type: "initFailed", causes: (err as { details?: { causes?: string[] } }).details?.causes ?? [String((err as Error)?.message ?? err)] }),
);
