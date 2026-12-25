// @vitest-environment jsdom
/** MVP plan M4: Predict — comparison with significance tests, a History record per run, imports with per-model checkboxes. */
import "fake-indexeddb/auto";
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
import { sessionRecords, resetSessionForTests, getSlot } from "../../src/registry/store";
import { until } from "../helpers/mount";
import { toasts } from "../../src/ui/store/notifications";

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
  const nx = Array.from({ length: 24 }, (_, k) => k * 1.6 + 0.3);
  fresh = await createDataset({ id: "n", rowCount: 24, columns: [f("x", nx), f("y", nx.map((v, k) => 3 * v + 2 + (k % 4) * 0.7)), c("cls", nx.map((v) => (v < 19.5 ? "low" : "high")))] });
});

beforeEach(async () => {
  await resetSessionForTests();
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


async function waitRecord() {
  for (let i = 0; i < 200; i++) {
    if (sessionRecords.value.some((r) => r.type === "prediction")) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error("no prediction record");
}

async function twoModels(target: string, a: string, b: string) {
  const ma = await trainModel(target, a);
  const mb = await trainModel(target, b);
  await pr.addSessionModel(ma.id);
  await pr.addSessionModel(mb.id);
  pr.dataDatasetId.value = "n";
}

describe("Predict M4", () => {
  it("regression: significance tests on the absolute errors, and one session record per run", async () => {
    await twoModels("y", "linear_regression", "decision_tree_regressor");
    const view = mount(h(PredictPage, {}));
    await view.act(() => pr.makePredictions());
    const s = pr.predictState.value!;
    expect(s.status).toBe("done");
    expect(s.pairs!.length).toBe(1);
    const pair = s.pairs![0]!;
    expect(pair.comparison.comparable).toBe(true);
    expect(pair.errorTests!.rows).toBe(24);
    expect(pair.errorTests!.pairedT!.pValue).toBeGreaterThanOrEqual(0);
    expect(q(view.el, "predict-tests").textContent).toContain("Paired t-test");
    await waitRecord();
    const rec = sessionRecords.value.find((r) => r.type === "prediction")!;
    expect(rec.facts.length).toBe(2);
    const run = (await getSlot(rec.id, "run")) as unknown as pr.PredictionRunFileT;
    expect(run.format).toBe("spinoml-prediction-run");
    expect(run.models.length).toBe(2);
    expect(run.outputs[0]!.output!.sets[0]!.rowIds.length).toBe(24);
    view.unmount();
  });

  it("classification: McNemar and DeLong; models predicted on different targets are not compared", async () => {
    await twoModels("cls", "logistic_regression", "decision_tree_classifier");
    await pr.makePredictions();
    const c = pr.predictState.value!.pairs![0]!.comparison;
    expect(c.comparable).toBe(true);
    expect(c.mcnemar).not.toBeNull();
    expect(c.delong).not.toBeNull();
    // A regression model on y next to a classifier: the guard explains why there is no test.
    const r = await trainModel("y", "linear_regression");
    await pr.addSessionModel(r.id);
    await pr.makePredictions();
    const guarded = pr.predictState.value!.pairs!.filter((p) => !p.comparison.comparable);
    expect(guarded.length).toBe(2);
    expect(guarded[0]!.comparison.reason).toBeTruthy();
  });


  it("no prediction configuration any more: outputs, report and the main element; models sorted by a metric", async () => {
    await twoModels("y", "linear_regression", "decision_tree_regressor");
    const view = mount(h(PredictPage, {}));
    expect(view.el.querySelector('[data-testid="predict-save-config"]')).toBeNull();
    expect(q(view.el, "predict-upload").textContent).toContain("Upload Trained Model(s) (JSON)");
    expect(q(view.el, "predict-upload-note").textContent).toBe("You can upload one or more Trained Model(s) in JSON: multiple files will be processed in a loop.");
    await view.act(() => pr.makePredictions());
    await waitRecord();
    const of = (type: string) => sessionRecords.value.filter((r) => r.type === type);
    expect(of("predictionConfig").length).toBe(0);
    expect(of("predictionOutputs").length).toBe(1);
    expect(of("performanceReport").length).toBe(1);
    const main = of("prediction")[0]!;
    expect(main.refs!.predictionConfig).toBeUndefined();
    expect(main.refs!.predictionOutputs).toEqual([of("predictionOutputs")[0]!.id]);
    await view.act(() => undefined);
    // Sort by a "lower is better" metric: the smaller error first, ranks on the cards and the table.
    const sel = q(view.el, "predict-sort") as HTMLSelectElement;
    expect([...sel.options].some((o) => o.value === "rmse")).toBe(true);
    await view.act(() => {
      sel.value = "rmse";
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    });
    const runs = pr.predictState.value!.runs;
    const rmse = runs.map((r) => r.result!.metrics!.metrics.find((m) => m.id === "rmse")!.value!);
    const best = rmse[0]! <= rmse[1]! ? 0 : 1;
    const cards = [...view.el.querySelectorAll('[data-testid^="predict-run-"]')].map((e) => e.getAttribute("data-testid"));
    expect(cards[0]).toBe(`predict-run-${best}`);
    expect(q(view.el, `predict-run-${best}`).textContent).toContain("1st · ");
    expect(q(view.el, "predict-compare").querySelector("thead th:nth-child(2)")!.textContent).toContain("1st");
    view.unmount();
  });

  it("the Models tab shows how to add a model even before any is trained", () => {
    tr.trainedModels.value = [];
    const view = mount(h(PredictPage, {}));
    const sel = q(view.el, "predict-add-session") as HTMLSelectElement;
    expect(sel).not.toBeNull();
    expect(sel.disabled).toBe(true);
    expect(q(view.el, "predict-no-trained").textContent).toBe("No model trained in this session yet: train one, or upload a model file.");
    view.unmount();
  });
});
