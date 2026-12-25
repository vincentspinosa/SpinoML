// @vitest-environment jsdom
/** UI plan U8 part 1: Train — task detection, algorithm filter, roles, validation dataset, pre-flight, fit, results. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace, setRole } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { workspace, adoptWorkspace } from "../../src/ui/store/workspace";
import { route, startRouter, parseHash } from "../../src/ui/router";
import * as tr from "../../src/ui/pages/train/state";
import * as sb from "../../src/ui/pages/prepare/state";
import { TrainPage } from "../../src/ui/pages/train/TrainPage";
import { newScript } from "../../src/pipeline/serialize";
import { heldOutPredictions, introspectionTables, metricsCsv, predictionDataset, predictionsCsv } from "../../src/ui/pages/train/results";
import { computeChart, getChart } from "../../src/charts/registry";
import { parseModelFile } from "../../src/models/bundle";
import { readBytes } from "../../src/ui/download";
import { setPaletteFromCssText } from "../../src/styles/palette";

const downloads: Array<{ name: string; blob: Blob }> = [];
URL.createObjectURL = ((b: Blob) => {
  downloads.push({ name: "", blob: b });
  return "blob:x";
}) as typeof URL.createObjectURL;
URL.revokeObjectURL = () => undefined;
HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
  downloads[downloads.length - 1]!.name = this.download;
};

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) });
const i = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Integer", identifierLike: false }, values: v.map(BigInt), valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement;
let reg: CanonicalDataset;
let val: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  setPaletteFromCssText(fs.readFileSync(path.join(root, "src/styles/palette.css"), "utf8"));
  const n = 40;
  const x = Array.from({ length: n }, (_, k) => k);
  reg = await createDataset({ id: "r", rowCount: n, columns: [f("x", x), f("noise", x.map((k) => (k * 7) % 5)), i("count", x.map((k) => k % 3)), c("grp", x.map((k) => (k % 2 ? "a" : "b"))), f("y", x.map((k) => 2 * k + 1 + ((k * 3) % 4) * 0.1))] });
  val = await createDataset({ id: "v", rowCount: 10, columns: [f("x", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), f("noise", [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]), i("count", [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]), c("grp", ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"]), f("y", [3, 5, 7, 9, 11, 13, 15, 17, 19, 21])] });
});

beforeEach(() => {
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "reg.csv", dataset: reg }).workspace);
  tr.algorithmId.value = null;
  tr.targetChoice.value = undefined;
  tr.taskChoice.value = { mode: "auto", value: null };
  tr.featureSelector.value = { mode: "exclude", explicit: [], rules: [] };
  tr.trainDatasetId.value = null;
  tr.validationMode.value = "split";
  tr.validationDatasetId.value = null;
  tr.protocol.value = { kind: "holdout", test: 0.25, stratify: true, shuffle: true, nFolds: 4 };
  tr.fitState.value = null;
});

describe("Train state", () => {
  it("target is never chosen for the user; the task follows its type; an Integer target needs a choice", () => {
    expect(tr.targetId.value).toBeNull();
    expect(tr.task.value).toBe("unsupervised");
    expect(tr.targetSuggestions(reg)).toEqual(["y"]);
    tr.targetChoice.value = "y";
    expect(tr.task.value).toBe("regression");
    tr.targetChoice.value = "grp";
    expect(tr.task.value).toBe("classification");
    tr.targetChoice.value = "count";
    expect(tr.detectedTask.value!.ambiguous).toBe(true);
    expect(tr.task.value).toBeNull();
    expect(tr.blockers.value.map((b) => b.id)).toContain("task");
    tr.taskChoice.value = { mode: "manual", value: "classification" };
    expect(tr.task.value).toBe("classification");
  });

  it("algorithms follow the answer; Show all models (no answer) lists every model, with a dataset too", () => {
    tr.targetChoice.value = "y";
    tr.setAnswer("number");
    const ids = tr.visibleAlgorithms.value.map((a) => a.id);
    expect(ids).toContain("ridge");
    expect(ids).not.toContain("logistic_regression");
    expect(ids).not.toContain("kmeans");
    tr.setAnswer(null);
    expect(tr.visibleAlgorithms.value.length).toBe(tr.algorithms.value.length);
    expect(tr.visibleAlgorithms.value.map((a) => a.id)).toContain("kmeans");
    tr.algorithmId.value = "kmeans";
    expect(tr.blockers.value.map((b) => b.id)).toContain("fit");
  });

  it("roles: the target is never a feature; unselected features are excluded", () => {
    tr.targetChoice.value = "y";
    expect(tr.featureIds.value.sort()).toEqual(["count", "grp", "noise", "x"]);
    tr.featureSelector.value = { mode: "include", explicit: ["x", "y"], rules: [] };
    expect(tr.featureIds.value).toEqual(["x"]);
    expect(tr.experimentRoles.value).toMatchObject({ y: "target", x: "feature", noise: "exclude", grp: "exclude" });
  });

  it("a validation dataset joins the training rows with row ids kept apart; type mismatches are refused", async () => {
    const j = await tr.joinForValidation(reg, val);
    expect(j.dataset.rowIds.length).toBe(50);
    expect(j.trainIds[0]).toBe("train:r000000001");
    expect(j.valIds[0]).toBe("validation:r000000001");
    const bad = await createDataset({ id: "b", rowCount: 1, columns: [c("x", ["1"])] });
    await expect(tr.joinForValidation(reg, bad)).rejects.toThrow(/Float in the training dataset/);
  });

  it("fits with hold-out, and with a validation dataset (scores labelled validation)", async () => {
    tr.targetChoice.value = "y";
    tr.algorithmId.value = "linear_regression";
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    await tr.fit();
    let s = tr.fitState.value!;
    expect(s.error).toBeNull();
    expect(s.status).toBe("done");
    expect(s.result!.summary.test!.r2!.mean).toBeGreaterThan(0.99);
    tr.trainDatasetId.value = "r"; // chosen in the Data section: a new dataset does not replace it
    workspace.value = addImportedDataset(workspace.value, { name: "val.csv", dataset: val }).workspace;
    tr.validationMode.value = "dataset";
    expect(tr.blockers.value.map((b) => b.id)).toContain("validation");
    tr.validationDatasetId.value = "v";
    await tr.fit();
    s = tr.fitState.value!;
    expect(s.error).toBeNull();
    expect(s.evalLabel.test).toBe("validation");
    expect(s.result!.final.nTrainRows).toBe(40);
    expect(s.result!.splits[0]!.evals[0]!.rowIds.length).toBe(10);
  });
});

describe("Train page", () => {
  it("pre-flight fix adds a step to the Preprocess script", async () => {
    startRouter();
    const withMissing = await createDataset({ id: "m", rowCount: 4, columns: [f("a", [1, null, 3, 4]), f("y", [1, 2, 3, 4])] });
    let ws = addImportedDataset(createWorkspace(), { name: "m.csv", dataset: withMissing }).workspace;
    ws = setRole(ws, "m", "y", "target").workspace;
    adoptWorkspace(ws);
    sb.script.value = newScript("s");
    sb.inputRef.value = null;
    route.value = parseHash("#/models/configuration");
    const m = mount(h(TrainPage, {}));
    expect(q(m.el, "train-issue-missing")).not.toBeNull();
    await m.act(() => q(m.el, "train-fix-missing").click());
    expect(sb.script.value.steps.map((s) => s.opId)).toEqual(["impute_simple"]);
    expect(sb.script.value.steps[0]!.columns.explicit).toEqual(["a"]);
    await until(() => route.value.name === "prepare");
    m.unmount();
  });

  it("choose the algorithm (Model Creation), then the target (Train a Model), train, see the metrics with the baseline", async () => {
    route.value = parseHash("#/models/create");
    const mc = mount(h(TrainPage, {}));
    const asel = q(mc.el, "train-algorithm") as HTMLSelectElement;
    await mc.act(() => {
      asel.value = "ridge";
      asel.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(q(mc.el, "train-algo-card").textContent).toContain("needs scaled features");
    mc.unmount();
    route.value = parseHash("#/models/configuration");
    const m = mount(h(TrainPage, {}));
    expect(q(m.el, "train-target-suggestion").textContent).toContain("y");
    expect((q(m.el, "train-fit") as HTMLButtonElement).disabled).toBe(true);
    const tsel = q(m.el, "train-target") as HTMLSelectElement;
    await m.act(() => {
      tsel.value = "y";
      tsel.dispatchEvent(new Event("change", { bubbles: true }));
    });
    // "grp" holds categories: the fit waits until it is encoded or left out.
    expect(q(m.el, "train-block-non_numeric").textContent).toContain("“grp”");
    expect((q(m.el, "train-fit") as HTMLButtonElement).disabled).toBe(true);
    await m.act(() => q(m.el, "train-fix-leave-out").click());
    expect(tr.featureIds.value).not.toContain("grp");
    await m.act(() => q(m.el, "train-fit").click());
    await until(() => tr.fitState.value?.status === "done");
    await m.act(() => undefined);
    expect(q(m.el, "train-log").textContent).toContain("Fitted ridge");
    const table = q(m.el, "train-metrics").textContent!;
    expect(table).toContain("R²");
    expect(table).toContain("Baseline (test)");
    m.unmount();
  });
});

describe("U8 part 2: results, exports", () => {
  async function fitted(target: string, algo: string, features: string[], proto = tr.protocol.value) {
    tr.targetChoice.value = target;
    tr.algorithmId.value = algo;
    tr.featureSelector.value = { mode: "include", explicit: features, rules: [] };
    tr.protocol.value = proto;
    await tr.fit();
    const s = tr.fitState.value!;
    if (s.error) throw new Error(s.error);
    return s.result!;
  }

  it("predictions, metrics and what the model learned as files and tables", async () => {
    const r = await fitted("y", "linear_regression", ["x", "noise"]);
    const held = heldOutPredictions(r);
    expect(held[0]!.set).toBe("test");
    expect(held[0]!.rowIds.length).toBe(10);
    const csv = predictionsCsv(r).split("\n");
    expect(csv[0]).toBe("row_id,set,true_y,predicted_y");
    expect(csv.length).toBe(12);
    expect(metricsCsv(r)).toContain("test,r2,");
    const intro = introspectionTables(r);
    expect(intro.perFeature!.rows.map((x) => x.name)).toEqual(["x", "noise"]);
    expect(intro.perFeature!.columns).toContain("coefficients");
    expect(intro.inference!.rows.map((x) => x.name)).toEqual(["const", "x", "noise"]);
    expect(intro.inference!.columns).toEqual(expect.arrayContaining(["coef", "se", "pValues"]));
    // Chart and the rows behind a point
    const ctx = { exports: (wasm.value as unknown as { exports: never }).exports, run: r, dataset: reg };
    const ch = computeChart("pred_vs_actual", ctx);
    const spec = getChart("pred_vs_actual");
    if (spec.rowsAt) expect(spec.rowsAt(ch.data, { seriesIndex: 0, dataIndex: 0 }, ctx)).toEqual([held[0]!.rowIds[0]]);
  });

  it("classification: labels and probabilities; cross-validation gives out-of-fold predictions; held-out rows only in the new dataset", async () => {
    const r = await fitted("grp", "logistic_regression", ["x", "noise"], { kind: "stratified_kfold", nFolds: 4, shuffle: true });
    expect(r.oof).not.toBeNull();
    const head = predictionsCsv(r).split("\n")[0];
    expect(head).toBe("row_id,set,true_grp,predicted_grp,proba_a,proba_b");
    expect(predictionsCsv(r)).toMatch(/out-of-fold,(a|b),(a|b),/);
    const { dataset, outputIds } = await predictionDataset(r, reg, "p");
    expect(dataset.rowIds.length).toBe(40);
    expect(dataset.columns.map((c) => c.meta.name).slice(-4)).toEqual(["predicted_grp", "proba_a", "proba_b", "prediction_set"]);
    expect(outputIds.length).toBe(4);
  });



  it("results panel: chart, model file that parses back, predictions dataset in the workspace", async () => {
    await fitted("y", "linear_regression", ["x"]);
    const m = mount(h(TrainPage, {}));
    expect((q(m.el, "train-chart") as HTMLSelectElement).value).toBe("pred_vs_actual");
    expect(q(m.el, "train-chart-view")).not.toBeNull();
    expect(q(m.el, "train-introspection").textContent).toContain("x");
    downloads.length = 0;
    await m.act(() => q(m.el, "train-export-model").click());
    await until(() => downloads.length > 0);
    expect(downloads[0]!.name).toMatch(/_model\.json$/);
    const file = await parseModelFile(new TextDecoder().decode(await readBytes(downloads[0]!.blob)));
    expect(file.modelFormatVersion).toBe("2.0.0");
    await m.act(() => q(m.el, "train-add-predictions").click());
    await until(() => workspace.value.datasets.has("r-predictions"));
    const e = workspace.value.datasets.get("r-predictions")!;
    expect(e.versions[0]!.dataset.rowIds.length).toBe(10);
    expect(e.roles["pred:value"]).toBe("exclude");
    m.unmount();
  });
});

describe("U8 part 3: live loss, search, folds, foreign payload", () => {
  it("the neural network reports its loss while it trains", async () => {
    tr.targetChoice.value = "y";
    tr.algorithmId.value = "mlp";
    tr.setParams("mlp", { hiddenLayers: [4], epochs: 40, earlyStopping: false });
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    const seen: number[] = [];
    const stop = tr.fitState.subscribe((s) => s?.loss && seen.push(s.loss.length));
    await tr.fit();
    stop();
    expect(tr.fitState.value!.error).toBeNull();
    expect(seen.length).toBeGreaterThan(3);
    expect(Math.max(...seen)).toBe(40);
    expect(seen[0]!).toBeLessThan(40);
  });

  it("search: estimate, trials, best refitted and shown, use best configuration", async () => {
    tr.targetChoice.value = "y";
    tr.algorithmId.value = "ridge";
    tr.featureSelector.value = { mode: "include", explicit: ["x", "noise"], rules: [] };
    tr.protocol.value = { kind: "kfold", nFolds: 3, shuffle: true };
    const a = tr.algorithm.value!;
    tr.setSpaceEntry(a, "alpha", { on: true, dim: { kind: "list", values: [0.01, 1, 100] } });
    expect(tr.searchEstimate.value).toEqual({ candidates: 3, fits: 10, error: null });
    await tr.runTrainSearch();
    const s = tr.searchState.value!;
    expect(s.error).toBeNull();
    expect(s.outcome!.trials.length).toBe(3);
    const best = s.outcome!.bestParams!.alpha;
    expect([0.01, 1, 100]).toContain(best);
    // The best candidate wins on the cross-validated score, and is the result shown.
    const scores = s.outcome!.trials.map((x) => x.score!);
    expect(s.outcome!.trials[s.outcome!.bestIndex!]!.score).toBe(Math.max(...scores));
    expect(tr.fitState.value!.result!.params.alpha).toBe(best);
    expect(tr.useBestConfiguration()).toBe(true);
    expect(tr.paramsByAlgorithm.value.ridge!.alpha).toBe(best);
  });

  it("results show the folds of a cross-validation and the linear payload export", async () => {
    tr.targetChoice.value = "y";
    tr.algorithmId.value = "linear_regression";
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    tr.protocol.value = { kind: "kfold", nFolds: 4, shuffle: true };
    await tr.fit();
    const m = mount(h(TrainPage, {}));
    const folds = q(m.el, "train-fold-view");
    expect(folds.querySelectorAll("tbody tr").length).toBe(4);
    downloads.length = 0;
    await m.act(() => q(m.el, "train-export-foreign").click());
    await until(() => downloads.length > 0);
    expect(downloads[0]!.name).toMatch(/_linear_payload\.json$/);
    const payload = JSON.parse(new TextDecoder().decode(await readBytes(downloads[0]!.blob)));
    expect(payload.algorithmId).toBe("linear_regression");
    m.unmount();
  });
});
