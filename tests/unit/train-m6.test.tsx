// @vitest-environment jsdom
/** Plan MVP Improvement M6: Create & Train Models — the answer filter, the target choices, Early stopping, the three views. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "fake-indexeddb/auto";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { route, parseHash } from "../../src/ui/router";
import * as tr from "../../src/ui/pages/train/state";
import { TrainPage } from "../../src/ui/pages/train/TrainPage";
import { getAlgorithm, listAlgorithms } from "../../src/models/registry";
import { deleteRecord, sessionRecords, resetSessionForTests } from "../../src/registry/store";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
let ds: CanonicalDataset;
let numericOnly: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  const n = 30;
  const x = Array.from({ length: n }, (_, k) => k);
  ds = await createDataset({ id: "d", rowCount: n, columns: [f("x", x.map((k) => k * 1.5)), c("kind", x.map((k) => ["a", "b", "c"][k % 3]!)), c("yes", x.map((k) => (k % 2 ? "yes" : "no"))), f("price", x.map((k) => k * 2 + 1))] });
  numericOnly = await createDataset({ id: "n", rowCount: n, columns: [f("u", x.map((k) => k * 0.37)), f("v", x.map((k) => k * k))] });
});

beforeEach(async () => {
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
  tr.algorithmId.value = null;
  tr.targetChoice.value = undefined;
  tr.taskChoice.value = { mode: "auto", value: null };
  tr.predictAnswer.value = null;
  tr.paramsByAlgorithm.value = {};
  tr.trainDatasetId.value = null;
  tr.trainSeed.value = "0";
  route.value = parseHash("#/models");
  await resetSessionForTests();
});

describe("“What do you want to predict?”", () => {
  it("filters the models by answer", () => {
    for (const [a, fam] of [["number", "regression"], ["category", "classification"], ["yesno", "classification"]] as const) {
      tr.setAnswer(a);
      expect(tr.visibleAlgorithms.value.length).toBeGreaterThan(0);
      expect(tr.visibleAlgorithms.value.every((x) => x.needsTarget && (x.family === fam || !!x.resolveTask))).toBe(true);
    }
    tr.setAnswer("none");
    expect(tr.visibleAlgorithms.value.every((x) => !x.needsTarget)).toBe(true);
    expect(tr.targetId.value).toBeNull();
    tr.setAnswer(null);
    tr.trainDatasetId.value = null;
  });

  it("offers only fitting target columns, and hides answers the dataset cannot serve", () => {
    tr.setAnswer("number");
    expect(tr.fittingTargets(ds, "number").map((x) => x.meta.name)).toEqual(["x", "price"]);
    expect(tr.targetId.value).toBe("price");
    expect(tr.task.value).toBe("regression");
    expect(tr.fittingTargets(ds, "category").map((x) => x.meta.name)).toEqual(["kind", "yes"]);
    expect(tr.fittingTargets(ds, "yesno").map((x) => x.meta.name)).toEqual(["yes"]);
    tr.setAnswer("yesno");
    expect(tr.targetId.value).toBe("yes");
    expect(tr.task.value).toBe("classification");
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "n.csv", dataset: numericOnly }).workspace);
    expect(tr.possibleAnswers.value).toEqual(["number", "none"]);
  });
});

describe("Early stopping in the basic options", () => {
  it("gradient boosting: a checkbox turns nIterNoChange on, Patience sets it; the request is unchanged otherwise", async () => {
    tr.setAnswer("number");
    tr.algorithmId.value = "gradient_boosting_regressor";
    route.value = parseHash("#/models/create");
    const m = mount(h(TrainPage, {}));
    const box = q(m.el, "train-early-stopping-on") as HTMLInputElement;
    expect(box.checked).toBe(false);
    expect(q(m.el, "train-params-nIterNoChange")).toBeNull();
    expect(tr.paramsInForce(getAlgorithm("gradient_boosting_regressor")).nIterNoChange ?? null).toBeNull();
    await m.act(() => box.click());
    expect(tr.paramsInForce(getAlgorithm("gradient_boosting_regressor")).nIterNoChange).toBe(10);
    const pat = q(m.el, "train-patience") as HTMLInputElement;
    await m.act(() => {
      pat.value = "7";
      pat.dispatchEvent(new Event("change"));
    });
    expect(tr.paramsInForce(getAlgorithm("gradient_boosting_regressor")).nIterNoChange).toBe(7);
    expect(q(m.el, "train-es-tol")).not.toBeNull();
    expect(q(m.el, "train-es-validationFraction")).not.toBeNull();
    await m.act(() => (q(m.el, "train-early-stopping-on") as HTMLInputElement).click());
    expect(tr.paramsInForce(getAlgorithm("gradient_boosting_regressor")).nIterNoChange ?? null).toBeNull();
    m.unmount();
  });

  it("MLP: Patience, minimum improvement and validation fraction show in the basic view below Early stopping", () => {
    const mlp = listAlgorithms().find((a) => a.id.startsWith("mlp"))!;
    tr.algorithmId.value = mlp.id;
    tr.setParams(mlp.id, { earlyStopping: true });
    route.value = parseHash("#/models/create");
    const m = mount(h(TrainPage, {}));
    expect(q(m.el, "train-params-patience")).not.toBeNull();
    expect(q(m.el, "train-params-minImprovement")).not.toBeNull();
    m.unmount();
  });
});

describe("the two views", () => {
  it("Model Creation needs no dataset and shows every model; Train a Model saves its configuration; #/models opens the view that fits", async () => {
    adoptWorkspace(createWorkspace());
    const m = mount(h(TrainPage, {}));
    // No dataset: Model Creation, every answer plus Show all models (default).
    expect(q(m.el, "model-tab-create")!.getAttribute("aria-current")).toBe("page");
    expect((q(m.el, "train-answer-all") as HTMLInputElement).checked).toBe(true);
    expect(q(m.el, "train-answer-yesno")).not.toBeNull();
    expect(q(m.el, "train-go-import")).not.toBeNull();
    expect(q(m.el, "train-show-all")).toBeNull();
    expect(m.el.querySelector("h1")!.textContent).toBe("Model Creation");
    expect(q(m.el, "train-save-note")!.textContent).toBe("Download Model saves the model configuration as a file you can upload again later. SpinoML keeps nothing after you close this tab.");
    expect(q(m.el, "model-tab-train")).toBeNull();
    expect((q(m.el, "train-algorithm") as HTMLSelectElement).querySelectorAll("optgroup option").length).toBe(tr.algorithms.value.length);
    tr.algorithmId.value = "ridge";
    await m.act(async () => {
      await tr.saveModel();
    });
    expect(sessionRecords.value.some((r) => r.type === "model")).toBe(true);
    // The note says each button saves the model: unchanged, nothing new; deleted from History since, saved again.
    expect(await tr.saveModel()).toBeNull();
    await deleteRecord(sessionRecords.value.find((r) => r.type === "model")!.id);
    expect(await tr.saveModel()).not.toBeNull();
    expect(sessionRecords.value.filter((r) => r.type === "model").length).toBe(1);
    m.unmount();
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
    route.value = parseHash("#/models/configuration");
    const c2 = mount(h(TrainPage, {}));
    expect(q(c2.el, "train-config-model")!.textContent).toContain("Ridge");
    expect(c2.el.querySelector("h1")!.textContent).toBe("Train a Model");
    expect(q(c2.el, "model-tab-config")!.textContent).toBe("Train a Model");
    expect(q(c2.el, "train-fit-legend")!.textContent).toContain("Training Configuration");
    tr.setAnswer("number");
    await c2.act(async () => {
      await tr.saveTrainingConfig();
    });
    const rec = sessionRecords.value.find((r) => r.type === "trainingConfig")!;
    expect(rec.title).toContain("d.csv → price");
    c2.unmount();
    route.value = parseHash("#/models");
    const c3 = mount(h(TrainPage, {}));
    expect(q(c3.el, "model-tab-config")!.getAttribute("aria-current")).toBe("page");
    expect(q(c3.el, "train-save-both")).toBeNull();
    expect(q(c3.el, "train-seed")).not.toBeNull();
    c3.unmount();
    // A dataset with a model selected in neither view: Model Creation shows every model all the same.
    tr.setAnswer(null);
    route.value = parseHash("#/models/create");
    const c4 = mount(h(TrainPage, {}));
    expect((q(c4.el, "train-algorithm") as HTMLSelectElement).querySelectorAll("optgroup option").length).toBe(tr.algorithms.value.length);
    c4.unmount();
    tr.algorithmId.value = null;
    route.value = parseHash("#/models/configuration");
    const c5 = mount(h(TrainPage, {}));
    expect((q(c5.el, "train-config-model") as HTMLSelectElement).options[0]!.textContent).toBe("Select a saved model");
    c5.unmount();
  });

  it("the training configuration goes back into the form; the seed goes into the experiment", async () => {
    tr.setAnswer("number");
    tr.algorithmId.value = "ridge";
    tr.trainSeed.value = "42";
    const cfg = tr.trainingConfigFile()!;
    expect(cfg.target).toBe("price");
    tr.trainSeed.value = "0";
    tr.targetChoice.value = "x";
    expect(tr.applyTrainingConfig(cfg)).toEqual([]);
    expect(tr.targetId.value).toBe("price");
    expect(tr.trainSeed.value).toBe("42");
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    const e = await tr.buildExperiment();
    expect(e.config.protocol.seed).toBe("42");
  });

  it("Start Training saves the model and the configuration, then the Create & Train main element referencing them", async () => {
    tr.setAnswer("number");
    tr.algorithmId.value = "ridge";
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    await tr.fit();
    await until(() => sessionRecords.value.some((r) => r.type === "trainingRun"));
    const run = sessionRecords.value.find((r) => r.type === "trainingRun")!;
    const ids = (type: string) => sessionRecords.value.filter((r) => r.type === type).map((r) => r.id);
    expect(run.title).toBe("Ridge regression on d.csv");
    expect(run.refs!.training!.length).toBe(1);
    expect(ids("model")).toContain(run.refs!.model![0]);
    expect(ids("trainingConfig")).toContain(run.refs!.trainingConfig![0]);
  });
});

describe("Model Creation without a dataset", () => {
  it("a model chosen after the answer never shows the task warning; Upload Model JSON stands alone", async () => {
    adoptWorkspace(createWorkspace());
    route.value = parseHash("#/models/create");
    tr.predictAnswer.value = "number";
    tr.algorithmId.value = "mlp";
    const m = mount(h(TrainPage, {}));
    expect(q(m.el, "train-algo-card")!.textContent).not.toContain("does not fit the task");
    tr.predictAnswer.value = "category";
    tr.algorithmId.value = "random_forest_classifier";
    await m.act(() => undefined);
    expect(q(m.el, "train-algo-card")!.textContent).not.toContain("does not fit the task");
    expect(m.el.textContent).toContain("Upload Model JSON");
    expect(q(m.el, "train-upload-note")).toBeNull();
    m.unmount();
    tr.predictAnswer.value = null;
    tr.algorithmId.value = null;
  });
});
