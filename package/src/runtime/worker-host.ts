/**
 * Worker thread entry: one engine instance, the shared job
 * table (`JOBS`, src/workers/jobs.ts) and dataset cache by fingerprint, one job at a time. Each job
 * runs in an arena scope of the engine's memory (`withArenaScope`): the Wasm buffers it allocates
 * are released when it ends.
 */
import { parentPort, workerData } from "node:worker_threads";
import { JOBS, resolveDatasets } from "../../../src/workers/jobs";
import { messageBytes } from "../../../src/workers/message-size";
import { withArenaScope } from "../../../src/engine/memory";
import { engineIdentity } from "../../../src/engine/load";
import { isDataset } from "../../../src/workers/datasets-wire";
import { unpacker } from "../../../src/workers/dataset-pack";
import type { CanonicalDataset } from "../../../src/dataset/types";
import type { EngineExports } from "../../../src/engine/types";
import { startEngine } from "./start";
import type { FromWorker, ToWorker, WorkerInit, WorkerStart } from "./protocol";

if (!parentPort) throw new Error("worker-host.cjs runs in a worker thread (the package starts it).");
const port = parentPort;
const flag = new Int32Array((workerData as WorkerInit).cancel);
const datasets = new Map<string, CanonicalDataset>();
/** Models, by key (runtime/shared.ts). */
const shared = new Map<string, unknown>();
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

interface PredictPayload {
  dataset: unknown;
  models: Array<{ file: { $shared: string } }>;
}
/** A prediction's models are those already here; its rows too, unless they came with it. */
function predictPayload(p: PredictPayload): unknown {
  return { ...p, dataset: isDataset(p.dataset) ? p.dataset : resolveDatasets(p.dataset, datasets), models: p.models.map((m) => ({ ...m, file: shared.get(m.file.$shared) })) };
}

/** Above this size, the program is asked if it can hold a result: receiving it without the room would stop the program. */
const LARGE_RESULT = 4 * 1024 * 1024;
let answer: (ok: boolean) => void = () => {};
function hasRoom(id: number, bytes: number): Promise<boolean> {
  post({ type: "large", id, bytes });
  return new Promise((resolve) => (answer = resolve));
}

async function handle(msg: ToWorker): Promise<void> {
  if (msg.type === "room") return;
  if (msg.type === "dataset") {
    const ds = "plain" in msg.dataset ? msg.dataset.plain : unpacker()(msg.dataset);
    datasets.set(ds.fingerprint, ds);
    return;
  }
  if (msg.type === "shared") {
    shared.set(msg.key, msg.value);
    return;
  }
  if (msg.type === "dropShared") {
    for (const k of msg.keys) shared.delete(k);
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
    const payload = (msg.kind === "predict.models" ? predictPayload(msg.payload as PredictPayload) : resolveDatasets(msg.payload, datasets)) as never;
    const engine = ex;
    const result = await withArenaScope(engine, async () =>
      handler(engine, payload, {
        progress: (p) => post({ type: "progress", id: msg.id, progress: p }),
        isCancelled: () => Atomics.load(flag, 0) === 1,
      }),
      true,
    );
    const bytes = messageBytes(result);
    if (bytes > LARGE_RESULT && !(await hasRoom(msg.id, bytes))) return;
    post({ type: "result", id: msg.id, result, memoryBytes: engine.memory.buffer.byteLength });
  } catch (err) {
    post({ type: "error", id: msg.id, error: errorOf(err) });
  }
}

// The bootstrap (pool.ts) runs this program with the start message it received.
declare const spinomlStart: WorkerStart;

startEngine(spinomlStart.engine).then(
  (engine) => {
    ex = engine;
    port.on("message", (msg: ToWorker) => {
      // The running job waits for it: not in the queue.
      if (msg.type === "room") return answer(msg.ok);
      queue = queue.then(() => handle(msg));
    });
    post({ type: "ready", identity: engineIdentity(engine) });
  },
  (err: unknown) => post({ type: "initFailed", causes: (err as { details?: { causes?: string[] } }).details?.causes ?? [String((err as Error)?.message ?? err)] }),
);
