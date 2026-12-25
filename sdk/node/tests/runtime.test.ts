/**
 * Engine runtime (SDK Implementation, Step 4 C): the engine loads in Node with the website's
 * identity; the worker pool runs jobs in parallel with the website's job table and gives the same
 * results as the same call on this thread; datasets travel once per worker; cancel, force cancel,
 * recycling and close.
 */
import { afterAll, describe, expect, it } from "vitest";
import { runExperiment } from "../../../src/evaluation/protocol";
import { loadEngine } from "../src/runtime/engine";
import { Pool } from "../src/runtime/pool";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { CancelledError, OptionError } from "../src/internal/errors";
import { dataset, numericCsv, rolesWithTarget, unitTestEngine } from "./helpers";

/** Results without their durations (…Ms fields): everything else must be identical. */
const withoutTimes = (v: unknown): unknown =>
  JSON.parse(JSON.stringify(v, (k, x) => (/Ms$/.test(k) || k === "timings" ? undefined : typeof x === "bigint" ? x.toString() : x)));
const holdout = { kind: "holdout", test: 0.25, shuffle: true, stratify: false, seed: "0" } as const;
const handles = () => process.getActiveResourcesInfo().filter((t) => t === "MessagePort" || t === "Worker").length;
const baseline = handles();

afterAll(async () => {
  await SpinoML.close();
});

/** A long MLP training (it checks for cancellation between epochs). */
async function longJob() {
  const ds = await dataset(numericCsv(400, 3), "long");
  return { input: { dataset: ds, roles: rolesWithTarget(ds, "y") }, config: { algorithmId: "mlp", params: { epochs: 100000, batchSize: 8 }, task: "regression", protocol: { kind: "none", seed: "0" }, baselines: false } };
}

describe("engine", () => {
  it("loads in Node with the identity the unit tests compute", async () => {
    const ex = await loadEngine();
    const { identity } = await unitTestEngine();
    const { engineIdentity } = await import("../../../src/engine/load");
    expect(engineIdentity(ex)).toBe(identity);
    expect(SpinoML.version.engine_identity).toBe(identity);
    expect(SpinoML.version.sdk).toMatch(/^\d+\.\d+\.\d+$/);
  });
});

describe("worker pool", () => {
  it("runs 4 jobs on 4 workers, each dataset sent once per worker, with the results of this thread", async () => {
    SpinoML.configure({ workers: 4 });
    await SpinoML.ready();
    const pool = workerPool();
    const ds = await dataset(numericCsv(120), "parallel");
    const algs = ["linear_regression", "ridge", "knn_regressor", "random_forest_regressor"];
    const payload = (algorithmId: string) => ({ input: { dataset: ds, roles: rolesWithTarget(ds, "y") }, config: { algorithmId, task: "regression", protocol: holdout, baselines: false } });
    const t0 = Date.now();
    const results = await Promise.all(algs.map((a) => pool.submit<Record<string, unknown>>("experiment.run", payload(a)).promise));
    expect(Date.now() - t0).toBeLessThan(60_000);
    expect(pool.stats.datasetsSent).toBe(4);
    const { ex } = await unitTestEngine();
    for (let i = 0; i < algs.length; i++) {
      const here = await runExperiment(ex, payload(algs[i]!).input, payload(algs[i]!).config as never);
      expect(withoutTimes(results[i]), algs[i]).toEqual(withoutTimes(here));
    }
    // Same dataset again: no new transfer.
    await Promise.all(algs.map((a) => pool.submit("experiment.run", payload(a)).promise));
    expect(pool.stats.datasetsSent).toBe(4);
  });

  it("reports progress, and an unknown job as an error (the worker keeps running)", async () => {
    const pool = workerPool();
    const seen: unknown[] = [];
    const ds = await dataset(numericCsv(60), "progress");
    await pool.submit("experiment.run", { input: { dataset: ds, roles: rolesWithTarget(ds, "y") }, config: { algorithmId: "mlp", params: { epochs: 3 }, task: "regression", protocol: { kind: "none", seed: "0" }, baselines: false } }, { onProgress: (p) => seen.push(p) }).promise;
    expect(seen.length).toBeGreaterThan(0);
    const started = pool.stats.started;
    await expect(pool.submit("no.such.job", {}).promise).rejects.toThrow(/Unknown job kind/);
    expect(pool.stats.started).toBe(started);
  });

  it("cooperative cancel stops the job at its next check; the worker is kept", async () => {
    const pool = workerPool();
    const started = pool.stats.started;
    let progressed!: () => void;
    const first = new Promise<void>((r) => (progressed = r));
    const job = pool.submit("experiment.run", await longJob(), { onProgress: () => progressed() });
    await first;
    job.cancel();
    await expect(job.promise).rejects.toBeInstanceOf(CancelledError);
    expect(pool.stats.started).toBe(started);
  });

  it("force cancel stops the worker at once and replaces it", async () => {
    const pool = workerPool();
    const started = pool.stats.started;
    const ac = new AbortController();
    let progressed!: () => void;
    const first = new Promise<void>((r) => (progressed = r));
    const job = pool.submit("experiment.run", await longJob(), { onProgress: () => progressed(), signal: ac.signal });
    await first;
    const t0 = Date.now();
    job.cancel({ force: true });
    await expect(job.promise).rejects.toBeInstanceOf(CancelledError);
    expect(Date.now() - t0).toBeLessThan(2_000);
    expect(pool.stats.started).toBe(started + 1);
    // An AbortSignal cancels too; a job still queued never starts.
    const queued = pool.submit("experiment.run", await longJob(), { signal: ac.signal });
    ac.abort();
    await expect(queued.promise).rejects.toBeInstanceOf(CancelledError);
    const ds = await dataset(numericCsv(40), "after");
    await expect(pool.submit("experiment.run", { input: { dataset: ds, roles: rolesWithTarget(ds, "y") }, config: { algorithmId: "ridge", task: "regression", protocol: holdout, baselines: false } }).promise).resolves.toBeTruthy();
  });

  it("replaces a worker after max_jobs_per_worker jobs", async () => {
    const pool = new Pool({ workers: 1, max_jobs_per_worker: 2 });
    const ds = await dataset(numericCsv(40), "recycle");
    const p = { input: { dataset: ds, roles: rolesWithTarget(ds, "y") }, config: { algorithmId: "ridge", task: "regression", protocol: holdout, baselines: false } };
    for (let i = 0; i < 5; i++) await pool.submit("experiment.run", p).promise;
    expect(pool.stats.recycled).toBe(2);
    expect(pool.stats.datasetsSent).toBe(3);
    await pool.close();
  });

  it("configure is validated, and refused while computations run", async () => {
    expect(() => SpinoML.configure({ workers: 0 })).toThrow(OptionError);
    expect(() => SpinoML.configure({ wrkers: 2 } as never)).toThrow(/did you mean "workers"/);
    const pool = workerPool();
    const job = pool.submit("experiment.run", await longJob());
    expect(() => SpinoML.configure({ workers: 2 })).toThrow(/computations are running/);
    job.cancel({ force: true });
    await job.promise.catch(() => {});
  });

  it("close() fails queued jobs, stops every worker and leaves no thread handle", async () => {
    const pool = workerPool();
    const job = pool.submit("experiment.run", await longJob());
    const outcome = job.promise.catch((e: unknown) => e);
    await SpinoML.close();
    expect(await outcome).toBeInstanceOf(CancelledError);
    expect(() => pool.submit("experiment.run", {})).toThrow(/close\(\) was called/);
    await new Promise((r) => setTimeout(r, 50));
    expect(handles()).toBe(baseline);
    // A later computation starts a new pool.
    expect(workerPool()).not.toBe(pool);
    await SpinoML.close();
  });
});
