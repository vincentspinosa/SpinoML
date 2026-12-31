/**
 * `SpinoML`: the engine runtime's settings and lifecycle.
 *   SpinoML.configure({ workers: 4 });   // optional: worker threads (default: CPUs − 1, at least 1)
 *   await SpinoML.ready();               // optional: every computation starts the engine itself
 *   SpinoML.version;                     // { package, engine, engineIdentity }
 *   await SpinoML.close();               // stops the worker threads (a later computation starts them again)
 */
import os from "node:os";
import type { ParamSpec } from "../../../src/core/params";
import { OptionError } from "../internal/errors";
import { validateOptions } from "../internal/options";
import { ENGINE_ID, PACKAGE_VERSION } from "../internal/version";
import { loadEngine, loadedEngineIdentity, resetEngine, runtimeFiles } from "./engine";
import { Pool, type PoolOptions } from "./pool";

export interface ConfigureOptions {
  /** Worker threads, each with its own engine (default: the number of CPUs − 1, at least 1). */
  workers?: number;
  /** Replace a worker thread after this many computations (default null: only when its engine's memory has grown large). */
  maxJobsPerWorker?: number | null;
  /** Read the engine from this file (dist/engine/spinoml-engine.wasm) instead of the copy held by the package's code; null: the package's. */
  enginePath?: string | null;
  /** Read the worker threads' program from this file (dist/runtime/worker-host.cjs); null: the package's. */
  workerPath?: string | null;
}

export interface VersionInfo {
  package: string;
  engine: string;
  /** The running engine's identity (version reported by the binary, SIMD), or null before it is loaded. */
  engineIdentity: string | null;
}

const SPECS: readonly ParamSpec[] = [
  { name: "workers", type: "int", default: null, min: 1, max: 256, nullable: true },
  { name: "maxJobsPerWorker", type: "int", default: null, min: 1, nullable: true },
  { name: "enginePath", type: "string", default: null, nullable: true },
  { name: "workerPath", type: "string", default: null, nullable: true },
];

const defaults = (): PoolOptions => ({ workers: Math.max(1, os.availableParallelism() - 1), maxJobsPerWorker: null });
let settings: PoolOptions = defaults();
let pool: Pool | null = null;

export const SpinoML = {
  configure(options: ConfigureOptions = {}): void {
    const v = validateOptions(SPECS, options, "SpinoML.configure");
    if (pool && pool.pending > 0) throw new OptionError("SpinoML.configure: computations are running; configure before them or after they end.", { pending: pool.pending });
    const base = defaults();
    settings = {
      workers: typeof v.workers === "number" ? v.workers : v.workers === null ? base.workers : settings.workers,
      maxJobsPerWorker: v.maxJobsPerWorker !== undefined ? (v.maxJobsPerWorker as number | null) : settings.maxJobsPerWorker,
    };
    for (const k of ["enginePath", "workerPath"] as const) {
      const p = v[k] as string | null | undefined;
      if (p === undefined || p === runtimeFiles[k]) continue;
      runtimeFiles[k] = p;
      if (k === "enginePath") resetEngine();
    }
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
    return { package: PACKAGE_VERSION, engine: ENGINE_ID, engineIdentity: loadedEngineIdentity() };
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
