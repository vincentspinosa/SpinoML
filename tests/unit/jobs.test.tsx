// @vitest-environment jsdom
/** UI plan U3: job layer over the real worker code run in-process (structured-clone messages). */
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { attachWorker, type WorkerRequest, type WorkerResponse, type WorkerScopeLike } from "../../src/workers/engine-worker";
import { JOBS } from "../../src/workers/jobs";
import { instantiateEngine } from "../../src/engine/load";
import { JobCancelledError, JobClient, EngineUnavailableError, jobs, setJobClient } from "../../src/ui/jobs";
import { JobsPanel } from "../../src/ui/jobs/JobsPanel";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { runExperiment } from "../../src/evaluation/protocol";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const wasm = fs.readFileSync(path.join(root, "build/spinoml-engine.wasm"));
const wasmBase64 = Buffer.from(wasm).toString("base64");

/** A Worker stand-in running `attachWorker` in-process; messages are structured-cloned like postMessage. */
class FakeWorker {
  onmessage: ((ev: MessageEvent<WorkerResponse>) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  terminated = false;
  sent: WorkerRequest[] = [];
  private scope: WorkerScopeLike;
  constructor(instantiate = instantiateEngine) {
    this.scope = {
      onmessage: null,
      postMessage: (m) => {
        const copy = structuredClone(m);
        setTimeout(() => {
          if (!this.terminated) this.onmessage?.({ data: copy } as MessageEvent<WorkerResponse>);
        }, 0);
      },
    };
    attachWorker(this.scope, instantiate);
  }
  postMessage(m: WorkerRequest) {
    if (this.terminated) return;
    this.sent.push(m);
    const copy = structuredClone(m);
    setTimeout(() => {
      if (!this.terminated) this.scope.onmessage?.({ data: copy } as MessageEvent<WorkerRequest>);
    }, 0);
  }
  terminate() {
    this.terminated = true;
  }
}

const col = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
let ds: CanonicalDataset;
beforeAll(async () => {
  const n = 80;
  const x = Array.from({ length: n }, (_, i) => Math.sin(i) * 3);
  ds = await createDataset({ id: "d", rowCount: n, columns: [col("x", x), col("y", x.map((v, i) => 2 * v + Math.cos(i)))] });
  (JOBS as Record<string, unknown>)["test.wait"] = async (_ex: unknown, p: { ms: number; value: number }, ctx: { progress(p: object): void }) => {
    ctx.progress({ stage: "waiting", done: 0, total: 1 });
    await new Promise((r) => setTimeout(r, p.ms));
    return p.value;
  };
});

let workers: FakeWorker[] = [];
const client = (instantiate = instantiateEngine) =>
  new JobClient(() => {
    const w = new FakeWorker(instantiate);
    workers.push(w);
    return w as unknown as Worker;
  }, wasmBase64);
afterEach(() => {
  workers = [];
  jobs.value = [];
  setJobClient(null);
});

describe("job layer (U3)", () => {
  it("runs runExperiment in the worker with progress; the result equals the direct call; each dataset is sent once", async () => {
    const c = client();
    const input = { dataset: ds, roles: { x: "feature", y: "target" } };
    const config = { algorithmId: "linear_regression", protocol: { kind: "kfold", nFolds: 4, seed: 1 } };
    const seen: string[] = [];
    const job = c.submit<Awaited<ReturnType<typeof runExperiment>>>("experiment.run", { input, config }, { label: "fit" });
    const stop = job.progress.subscribe((p) => p?.stage && seen.push(p.stage));
    const res = await job.result;
    stop();
    expect(job.status.value).toBe("done");
    expect(seen).toContain("fit");
    const s = await instantiateEngine(wasm);
    if (!s.ok) throw new Error("engine");
    const direct = await runExperiment(s.exports, input as never, config as never);
    expect(res.summary).toEqual(direct.summary);
    await c.submit("experiment.run", { input, config }).result;
    expect(workers[0]!.sent.filter((m) => m.type === "dataset").length).toBe(1);
  });

  it("import.run reads a file in the worker with its stages; same result as on the page (U6, audit 2.13)", async () => {
    const { runImport, defaultDraftSettings, DEFAULT_NUMERIC_CHOICES } = await import("../../src/ui/pages/import/run-import");
    const bytes = new TextEncoder().encode("a;b\n1,5;x\n2,5;y\n");
    const c = client();
    const stages: string[] = [];
    const job = c.submit<Awaited<ReturnType<typeof runImport>>>("import.run", { bytes, draft: defaultDraftSettings(), overrides: {}, datasetId: "f", numeric: DEFAULT_NUMERIC_CHOICES });
    const stop = job.progress.subscribe((p) => p?.stage && stages.push(p.stage));
    const out = await job.result;
    stop();
    expect(stages).toEqual(expect.arrayContaining(["read", "types"]));
    const direct = await runImport(bytes, defaultDraftSettings(), {}, "f");
    expect(out.final!.ok && out.final!.dataset.fingerprint).toBe(direct.final!.ok && direct.final!.dataset.fingerprint);
    expect(out.inferred.get("a")).toBe("Float");
  });

  it("pipeline.run runs a script in the worker with per-step progress; same output as the direct call (U7)", async () => {
    const { makeStep, newScript } = await import("../../src/pipeline/serialize");
    const { runPipeline } = await import("../../src/pipeline/executor");
    const pipeline = { ...newScript("s"), steps: [makeStep("scale_standard", ["x"]), makeStep("clip", ["y"], { lower: 0, upper: 5 })] };
    const roles = { x: "feature", y: "target" } as const;
    const c = client();
    const seen: number[] = [];
    const job = c.submit<Awaited<ReturnType<typeof runPipeline>>>("pipeline.run", { input: ds, roles, pipeline, others: {}, keep: false });
    const stop = job.progress.subscribe((p) => p?.done !== undefined && seen.push(p.done));
    const res = await job.result;
    stop();
    expect(seen).toEqual(expect.arrayContaining([0, 1]));
    const s = await instantiateEngine(wasm);
    if (!s.ok) throw new Error("engine");
    const direct = await runPipeline(s.exports, ds, roles, pipeline);
    expect(res.output.fingerprint).toBe(direct.output.fingerprint);
  });

  it("the neural network's loss history so far travels with the job progress (live loss curve, U8)", async () => {
    const input = { dataset: ds, roles: { x: "feature", y: "target" } };
    const config = { algorithmId: "mlp", params: { hiddenLayers: [3], epochs: 30, earlyStopping: false }, protocol: { kind: "none" } };
    const c = client();
    const lengths: number[] = [];
    const job = c.submit("experiment.run", { input, config });
    const stop = job.progress.subscribe((p) => p?.loss && lengths.push(p.loss.length));
    await job.result;
    stop();
    expect(lengths.length).toBeGreaterThan(3);
    expect(Math.max(...lengths)).toBe(30);
  });

  it("predict.models runs every model on the same rows in the worker, one step per model (U9)", async () => {
    const { runExperiment } = await import("../../src/evaluation/protocol");
    const { buildModelFileV2 } = await import("../../src/evaluation/model-file");
    const s = await instantiateEngine(wasm);
    if (!s.ok) throw new Error("engine");
    const r = await runExperiment(s.exports, { dataset: ds, roles: { x: "feature", y: "target" } }, { algorithmId: "linear_regression", protocol: { kind: "none" } } as never);
    const file = await buildModelFileV2(r, {});
    const c = client();
    const steps: number[] = [];
    const job = c.submit<Array<{ result: { predictions: unknown[] } | null; error: string | null }>>("predict.models", { dataset: ds, models: [{ file, label: "a" }, { file, label: "b" }] });
    const stop = job.progress.subscribe((p) => p?.done !== undefined && steps.push(p.done));
    const out = await job.result;
    stop();
    expect(out.length).toBe(2);
    expect(out[0]!.error).toBeNull();
    expect(out[0]!.result!.predictions.length).toBe(ds.rowIds.length);
    expect(steps).toEqual(expect.arrayContaining([0, 1, 2]));
  });

  it("cancel terminates the running job's worker; the job queued behind it runs on a fresh worker", async () => {
    const c = client();
    const slow = c.submit<number>("test.wait", { ms: 5000, value: 1, dataset: ds });
    const next = c.submit<number>("test.wait", { ms: 5, value: 2, dataset: ds });
    await new Promise((r) => setTimeout(r, 300));
    expect(slow.status.value).toBe("running");
    slow.cancel();
    await expect(slow.result).rejects.toBeInstanceOf(JobCancelledError);
    expect(slow.status.value).toBe("cancelled");
    expect(await next.result).toBe(2);
    expect(workers.length).toBe(2);
    expect(workers[0]!.terminated).toBe(true);
    expect(workers[1]!.sent.filter((m) => m.type === "dataset").length).toBe(1); // re-sent to the new worker
    const queued = c.submit<number>("test.wait", { ms: 2000, value: 3 });
    const after = c.submit<number>("test.wait", { ms: 5, value: 4 });
    after.cancel(); // still queued: removed without touching the worker
    await expect(after.result).rejects.toBeInstanceOf(JobCancelledError);
    expect(await queued.result).toBe(3);
    expect(workers.length).toBe(2);
  });

  it("engine errors and unknown kinds fail the job with the reason; a failed engine start fails every queued job", async () => {
    const c = client();
    await expect(c.submit("nope", {}).result).rejects.toThrow(/Unknown job kind/);
    await expect(c.submit("experiment.run", { input: { dataset: ds, roles: { x: "feature", y: "target" } }, config: { algorithmId: "does_not_exist", protocol: { kind: "holdout", test: 0.2, seed: 1 } } }).result).rejects.toThrow();
    const broken = client(async () => ({ ok: false as const, causes: ["WebAssembly is disabled by policy"] }));
    const a = broken.submit("test.wait", { ms: 1, value: 1 });
    const b = broken.submit("test.wait", { ms: 1, value: 2 });
    await expect(a.result).rejects.toBeInstanceOf(EngineUnavailableError);
    await expect(b.result).rejects.toBeInstanceOf(EngineUnavailableError);
    expect(broken.unavailable.value).toEqual(["WebAssembly is disabled by policy"]);
  });

  it("the jobs panel shows running work with Cancel", async () => {
    const c = client();
    setJobClient(c);
    const job = c.submit<number>("test.wait", { ms: 3000, value: 1 }, { label: "Long thing" });
    await new Promise((r) => setTimeout(r, 300));
    const m = mount(h(JobsPanel, {}));
    await m.act(() => new Promise((r) => setTimeout(r, 600)));
    expect(m.el.textContent).toContain("Long thing");
    expect(m.el.textContent).toContain("waiting");
    await m.act(() => (m.el.querySelector('[data-testid="job-cancel"]') as HTMLElement).click());
    await expect(job.result).rejects.toBeInstanceOf(JobCancelledError);
    await m.act(() => new Promise((r) => setTimeout(r, 600)));
    expect(m.el.textContent).toContain("cancelled");
    m.unmount();
  });
});
