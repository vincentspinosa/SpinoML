/**
 * `SpinoML` (SDK Implementation §18.3, Step 4 C T5): the engine runtime's settings and lifecycle.
 *   SpinoML.configure({ workers: 4 });   // optional: worker threads (default: CPUs − 1, at least 1)
 *   await SpinoML.ready();               // optional: every computation starts the engine itself
 *   SpinoML.version;                     // { sdk, engine, engine_identity }
 *   await SpinoML.close();               // stops the worker threads (a later computation starts them again)
 */
import os from "node:os";
import type { ParamSpec } from "../../../../src/core/params";
import { OptionError } from "../internal/errors";
import { validateOptions } from "../internal/options";
import { ENGINE_ID, SDK_VERSION } from "../internal/version";
import { loadEngine, loadedEngineIdentity } from "./engine";
import { Pool, type PoolOptions } from "./pool";

export interface ConfigureOptions {
  /** Worker threads, each with its own engine (default: the number of CPUs − 1, at least 1). */
  workers?: number;
  /** A worker thread is replaced after this many jobs, to cap engine memory growth (default 50). */
  max_jobs_per_worker?: number;
}

export interface VersionInfo {
  sdk: string;
  engine: string;
  /** The running engine's identity (version reported by the binary, SIMD), or null before it is loaded. */
  engine_identity: string | null;
}

const SPECS: readonly ParamSpec[] = [
  { name: "workers", type: "int", default: null, min: 1, max: 256, nullable: true },
  { name: "maxJobsPerWorker", type: "int", default: 50, min: 1 },
];

const defaults = (): PoolOptions => ({ workers: Math.max(1, os.availableParallelism() - 1), max_jobs_per_worker: 50 });
let settings: PoolOptions = defaults();
let pool: Pool | null = null;

export const SpinoML = {
  configure(options: ConfigureOptions = {}): void {
    const v = validateOptions(SPECS, options, "SpinoML.configure");
    if (pool && pool.pending > 0) throw new OptionError("SpinoML.configure: computations are running; configure before them or after they end.", { pending: pool.pending });
    const base = defaults();
    settings = {
      workers: typeof v.workers === "number" ? v.workers : v.workers === null ? base.workers : settings.workers,
      max_jobs_per_worker: typeof v.maxJobsPerWorker === "number" ? v.maxJobsPerWorker : settings.max_jobs_per_worker,
    };
    if (pool) {
      const old = pool;
      pool = null;
      void old.close();
    }
  },

  /** Load the engine (this thread and the worker threads). */
  async ready(): Promise<void> {
    await loadEngine();
    await workerPool().ready();
  },

  get version(): VersionInfo {
    return { sdk: SDK_VERSION, engine: ENGINE_ID, engine_identity: loadedEngineIdentity() };
  },

  /** Stop the worker threads; queued and running computations fail with CancelledError. */
  async close(): Promise<void> {
    const p = pool;
    pool = null;
    if (p) await p.close();
  },
};

/** The worker pool (started on first use, again after close()). */
export function workerPool(): Pool {
  if (!pool || pool.isClosed) pool = new Pool(settings);
  return pool;
}

/** The current settings (tests, diagnostics). */
export function poolSettings(): Readonly<PoolOptions> {
  return settings;
}
