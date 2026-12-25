// @vitest-environment jsdom
/** MLP pause / resume through the worker and the Train page (engines plan F-50, MVP D10). */
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { effect } from "@preact/signals";
import { mount, until } from "../helpers/mount";
import { FakeWorker } from "../helpers/fake-worker";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { JobClient, jobs, setJobClient } from "../../src/ui/jobs";
import { parseCheckpoint, serializeCheckpoint, type TrainingCheckpoint } from "../../src/engine/mlp-checkpoint";
import type { ExperimentResult } from "../../src/evaluation/protocol";
import * as tr from "../../src/ui/pages/train/state";
import { TrainPage } from "../../src/ui/pages/train/TrainPage";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const wasmBytes = fs.readFileSync(path.join(root, "build/spinoml-engine.wasm"));
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
let ds: CanonicalDataset;
const client = () => new JobClient(() => new FakeWorker() as unknown as Worker, Buffer.from(wasmBytes).toString("base64"));
const PARAMS = { hiddenLayers: [5], epochs: 40, batchSize: 8, earlyStopping: false };

beforeAll(async () => {
  const st = await instantiateEngine(wasmBytes);
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  const x = Array.from({ length: 60 }, (_, k) => Math.sin(k * 0.5) * 2);
  ds = await createDataset({ id: "d", rowCount: 60, columns: [f("x", x), f("y", x.map((v, k) => 3 * v + Math.cos(k)))] });
});

beforeEach(async () => {
  await resetSessionForTests();
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
  tr.trainedModels.value = [];
  tr.fitState.value = null;
  tr.paused.value = null;
  tr.trainDatasetId.value = "d";
  tr.validationMode.value = "split";
  tr.protocol.value = { kind: "kfold", nFolds: 3, stratify: false, shuffle: true };
  tr.taskChoice.value = { mode: "auto", value: null };
  tr.targetChoice.value = "y";
  tr.algorithmId.value = "mlp";
  tr.paramsByAlgorithm.value = { ...tr.paramsByAlgorithm.value, mlp: { ...(tr.paramsByAlgorithm.value.mlp ?? {}), ...PARAMS } };
  tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
});
afterEach(() => {
  jobs.value = [];
  setJobClient(null);
  delete (globalThis as { Worker?: unknown }).Worker;
});

const finalParams = (r: ExperimentResult) => (r.final.state as { params: number[] }).params;

describe("pause / resume in the worker", () => {
  it("checkpoints travel with the job; a new job resumes from one with the same result", async () => {
    const input = { dataset: ds, roles: { x: "feature", y: "target" } };
    const config = { algorithmId: "mlp", params: PARAMS, protocol: { kind: "kfold", nFolds: 3, seed: 1 } };
    const c = client();
    const cps: TrainingCheckpoint[] = [];
    const job = c.submit<ExperimentResult>("experiment.run", { input, config, checkpoints: true });
    const stop = job.progress.subscribe((p) => p?.checkpoint && cps.push(p.checkpoint as TrainingCheckpoint));
    const whole = await job.result;
    stop();
    expect(cps.length).toBeGreaterThan(20);
    const mid = parseCheckpoint(serializeCheckpoint(cps.find((x) => x.partial?.index === 2 && x.partial.state.epoch >= 20)!));
    const again = await c.submit<ExperimentResult>("experiment.run", { input, config, resume: mid }).result;
    expect(again.summary).toEqual(whole.summary);
    expect(finalParams(again)).toEqual(finalParams(whole));
  });
});

describe("Train page: Pause and Resume", () => {
  it("pauses at the next checkpoint, shows the paused training, resumes to the same model", async () => {
    (globalThis as { Worker?: unknown }).Worker = FakeWorker;
    setJobClient(client());
    expect(tr.pausable.value).toBe(true);
    await tr.fit();
    const uninterrupted = tr.fitState.value!.result!;
    expect(uninterrupted).toBeTruthy();

    const m = mount(h(TrainPage, {}));
    // Ask for the pause the moment the job exists (before any worker message is delivered): the
    // in-process worker runs the whole fit at once, so polling for the job would race with its end.
    let sawButton = false;
    const stop = effect(() => {
      const f = tr.fitState.value;
      if (f?.status === "running" && f.job && !tr.pausePending.peek()) {
        sawButton = f.pausable === true;
        tr.requestPause();
      }
    });
    const run = tr.fit();
    await run;
    stop();
    expect(sawButton).toBe(true);
    expect(tr.fitState.value!.status).toBe("paused");
    // [D10] the pause is a History element: checkpoint + metrics so far, "paused at epoch N".
    await until(() => sessionRecords.value.some((r) => r.type === "training" && /^paused at epoch \d+ of 40$/.test(r.status ?? "")));
    expect(sessionRecords.value.find((r) => r.status?.startsWith("paused"))!.slots.sort()).toEqual(["checkpoint", "metrics"]);
    const p = tr.paused.value!;
    expect(p.checkpoint.partial).toBeTruthy();
    expect(p.checkpoint.key).toBeTruthy();
    await m.act(() => {});
    expect(m.el.querySelector('[data-testid="train-paused"]')!.textContent).toContain("Stopped after epoch");

    // Other settings: the checkpoint is refused.
    tr.paramsByAlgorithm.value = { ...tr.paramsByAlgorithm.value, mlp: { ...tr.paramsByAlgorithm.value.mlp!, epochs: 41 } };
    await expect(tr.resumePaused()).rejects.toThrow(/another training/);
    tr.paramsByAlgorithm.value = { ...tr.paramsByAlgorithm.value, mlp: { ...tr.paramsByAlgorithm.value.mlp!, epochs: 40 } };

    await m.act(() => (m.el.querySelector('[data-testid="train-resume"]') as HTMLButtonElement).click());
    await until(() => tr.fitState.value?.status === "done", 10000);
    const resumed = tr.fitState.value!.result!;
    expect(resumed.summary).toEqual(uninterrupted.summary);
    expect(finalParams(resumed)).toEqual(finalParams(uninterrupted));
    expect(tr.paused.value).toBeNull();
    m.unmount();
  });
});
