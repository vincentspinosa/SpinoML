// @vitest-environment jsdom
/** UI plan U9: Predict — models from the session or files, schema check, several models on the same rows, metrics, extrapolation, threshold. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { workspace, adoptWorkspace } from "../../src/ui/store/workspace";
import { buildModelFileV2 } from "../../src/evaluation/model-file";
import { serializeModelFile } from "../../src/models/bundle";
import * as tr from "../../src/ui/pages/train/state";
import * as pr from "../../src/ui/pages/predict/state";
import { PredictPage } from "../../src/ui/pages/predict/PredictPage";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement;
let train: CanonicalDataset;
let fresh: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  const x = Array.from({ length: 40 }, (_, k) => k);
  train = await createDataset({ id: "t", rowCount: 40, columns: [f("x", x), f("y", x.map((k) => 3 * k + 2 + (k % 3) * 0.2)), c("cls", x.map((k) => (k < 20 ? "low" : "high")))] });
  // New rows: two inside the training range, one far outside (x = 500).
  fresh = await createDataset({ id: "n", rowCount: 3, columns: [f("x", [5, 30, 500]), f("y", [17, 92, 1502]), c("cls", ["low", "high", "high"])] });
});

beforeEach(async () => {
  let ws = addImportedDataset(createWorkspace(), { name: "train.csv", dataset: train }).workspace;
  ws = addImportedDataset(ws, { name: "new.csv", dataset: fresh }).workspace;
  adoptWorkspace(ws);
  tr.trainedModels.value = [];
  tr.trainDatasetId.value = "t";
  tr.validationMode.value = "split";
  tr.protocol.value = { kind: "holdout", test: 0.25, stratify: true, shuffle: true };
  tr.taskChoice.value = { mode: "auto", value: null };
  pr.models.value = [];
  pr.dataDatasetId.value = null;
  pr.predictState.value = null;
});

async function trainModel(target: string, algo: string) {
  tr.targetChoice.value = target;
  tr.algorithmId.value = algo;
  tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
  await tr.fit();
  if (tr.fitState.value!.error) throw new Error(tr.fitState.value!.error);
  return tr.trainedModels.value[0]!;
}

describe("Predict", () => {
  it("a model trained in the session predicts new rows: metrics, extrapolation flags, CSV", async () => {
    const m = await trainModel("y", "linear_regression");
    expect(tr.trainedModels.value.length).toBe(1);
    await pr.addSessionModel(m.id);
    pr.dataDatasetId.value = "n";
    const ck = pr.checks.value.get(pr.models.value[0]!.key)!;
    expect(ck).toMatchObject({ ok: true, targetPresent: true });
    await pr.makePredictions();
    const s = pr.predictState.value!;
    expect(s.error).toBeNull();
    const r = s.runs[0]!.result!;
    expect(r.predictions.length).toBe(3);
    expect(Number(r.predictions[2])).toBeGreaterThan(1400);
    expect(r.metrics!.metrics.map((x) => x.id)).toContain("r2");
    expect(r.extrapolation!.flagged).toEqual([false, false, true]);
    expect(r.extrapolation!.summary.perFeature.x).toBe(1);
    const csv = pr.newPredictionsCsv(r).split("\n");
    expect(csv[0]).toBe("row_id,prediction,extrapolation,out_of_range,mahalanobis_percentile");
    expect(csv[3]).toMatch(/^r000000003,[\d.]+,yes,x,/);
  });

  it("model files are checked against the data: a missing column refuses that model only", async () => {
    const m = await trainModel("y", "ridge");
    await pr.addModelFile("ridge.json", serializeModelFile(await buildModelFileV2(m.result, { inputColumns: m.inputColumns })));
    expect(pr.models.value[0]!.source).toBe("file");
    const noX = await createDataset({ id: "b", rowCount: 1, columns: [f("z", [1])] });
    workspace.value = addImportedDataset(workspace.value, { name: "bad.csv", dataset: noX }).workspace;
    pr.dataDatasetId.value = "b";
    const ck = pr.checks.value.get(pr.models.value[0]!.key)!;
    expect(ck.ok).toBe(false);
    expect(ck.errors.join(" ")).toMatch(/x/);
    expect(pr.runnable.value.length).toBe(0);
    await expect(pr.addModelFile("junk.json", "{\"a\":1}")).rejects.toThrow();
  });

  it("binary classification: the threshold is applied and shown", async () => {
    const m = await trainModel("cls", "logistic_regression");
    await pr.addSessionModel(m.id);
    pr.dataDatasetId.value = "n";
    pr.setThreshold(pr.models.value[0]!.key, 0.9);
    await pr.makePredictions();
    const r = pr.predictState.value!.runs[0]!.result!;
    expect(r.thresholdApplied).toBe(0.9);
    expect(r.classLabels!.length).toBe(2);
    expect(r.metrics).not.toBeNull();
    // Step 0 (Tests Completeness Scan), N9: the downloaded CSV uses the threshold shown: the second class
    // exactly where its probability is at least 0.9.
    const lines = pr.newPredictionsCsv(r).trim().split("\n");
    const head = lines[0]!.split(",");
    const pi = head.indexOf(`proba_${r.classLabels![1]}`);
    expect(pi).toBeGreaterThan(0);
    for (const l of lines.slice(1)) {
      const c = l.split(",");
      expect(c[1], l).toBe(Number(c[pi]) >= 0.9 ? String(r.classLabels![1]) : String(r.classLabels![0]));
    }
  });

  it("a new row with a missing cell is refused with the column named, never predicted with 0 or NaN (N12)", async () => {
    const m = await trainModel("y", "linear_regression");
    await pr.addSessionModel(m.id);
    const holed = await createDataset({ id: "h", rowCount: 2, columns: [{ ...f("x", [1, 2]), valid: [true, false] }] });
    workspace.value = addImportedDataset(workspace.value, { name: "holed.csv", dataset: holed }).workspace;
    pr.dataDatasetId.value = "h";
    const ck = pr.checks.value.get(pr.models.value[0]!.key);
    await pr.makePredictions();
    const s = pr.predictState.value;
    const msg = [s?.error, s?.runs[0]?.error, ...(ck?.errors ?? [])].filter(Boolean).join(" ");
    expect(msg).toMatch(/missing/i);
    expect(msg).toMatch(/\bx\b/);
    expect(s?.runs[0]?.result ?? null).toBeNull();
  });

  it("several models on the same rows: one card each and the metrics side by side", async () => {
    const a = await trainModel("y", "linear_regression");
    const b = await trainModel("y", "decision_tree_regressor");
    await pr.addSessionModel(a.id);
    await pr.addSessionModel(b.id);
    pr.dataDatasetId.value = "n";
    const view = mount(h(PredictPage, {}));
    expect(q(view.el, "predict-check-0").textContent).toContain("Reads these rows.");
    expect(q(view.el, "predict-run").textContent).toContain("2 model(s)");
    await view.act(() => pr.makePredictions());
    await view.act(() => undefined);
    expect(q(view.el, "predict-run-0")).not.toBeNull();
    expect(q(view.el, "predict-run-1")).not.toBeNull();
    const cmp = q(view.el, "predict-compare").textContent!;
    expect(cmp).toContain("Linear regression");
    expect(cmp).toContain("Decision tree");
    expect(q(view.el, "predict-preview-0").querySelectorAll("tbody tr").length).toBe(3);
    view.unmount();
  });
});
