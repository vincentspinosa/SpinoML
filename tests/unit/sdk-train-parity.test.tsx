// @vitest-environment jsdom
/**
 * SDK Implementation, Step 8 C T10 and A T5: the Node.js SDK's `train` builds exactly the
 * experiment Train a Model builds with no changes (factory values, nothing remembered), and the
 * configuration files the SDK writes are read by Create Model / Train's own upload functions.
 */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import "fake-indexeddb/auto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { resetSessionForTests } from "../../src/registry/store";
import { getAlgorithm } from "../../src/models/registry";
import type { ModelConfigFile, TrainingConfigFile } from "../../src/registry/formats";
import * as tr from "../../src/ui/pages/train/state";
import { Dataset } from "../../sdk/node/src/data/dataset";
import { stateOf } from "../../sdk/node/src/data/dataset";
import { Model } from "../../sdk/node/src/models/model";
import { givenParamsOf } from "../../sdk/node/src/models/model";
import { prepareTraining } from "../../sdk/node/src/models/train";
import { trainingConfigOf } from "../../sdk/node/src/models/trained";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-sdk-parity-"));
let d: Dataset;
let v: Dataset;

function csv(n: number, offset = 0): string {
  const lines = ["id,x1,x2,count,city,y"];
  for (let i = offset; i < n + offset; i++) lines.push([`P${i}`, (Math.sin(i * 0.7) * 10 + 50).toFixed(3), (Math.cos(i * 0.3) * 3).toFixed(3), String((i * 7) % 5), ["Paris", "Lyon", "Nice"][i % 3], (Math.sin(i * 0.7) * 2 + (i % 4) * 0.1).toFixed(3)].join(","));
  return `${lines.join("\n")}\n`;
}

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error("engine");
  wasm.value = s;
  d = await Dataset.fromText(csv(60), { name: "train.csv" });
  v = await Dataset.fromText(csv(20, 100), { name: "valid.csv" });
});

beforeEach(async () => {
  await resetSessionForTests();
  let ws = addImportedDataset(createWorkspace(), { name: "train.csv", dataset: stateOf(d).ds }).workspace;
  ws = addImportedDataset(ws, { name: "valid.csv", dataset: { ...stateOf(v).ds, id: "valid" } }).workspace;
  adoptWorkspace(ws);
  // Factory values: what a first visit to Train a Model shows.
  tr.trainDatasetId.value = stateOf(d).ds.id;
  tr.algorithmId.value = null;
  tr.paramsByAlgorithm.value = {};
  tr.targetChoice.value = undefined;
  tr.taskChoice.value = { mode: "auto", value: null };
  tr.featureSelector.value = { mode: "exclude", explicit: [], rules: [] };
  tr.validationMode.value = "split";
  tr.validationDatasetId.value = null;
  tr.protocol.value = { kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5, nRepeats: 3 };
  tr.trainSeed.value = "0";
  tr.predictAnswer.value = null;
});

const idOf = (ds: Dataset, name: string) => stateOf(ds).ds.columns.find((c) => c.meta.name === name)!.meta.id;

describe("the SDK's experiment is Train a Model's", () => {
  it("defaults: new Ridge().train(target, data) builds exactly the UI's experiment", async () => {
    expect(workspaceRoles()).toEqual(stateOf(d).roles);
    tr.algorithmId.value = "ridge";
    tr.targetChoice.value = idOf(d, "y");
    tr.excludeFeatures([idOf(d, "city")]);
    const ui = await tr.buildExperiment();
    const sdk = await prepareTraining(getAlgorithm("ridge"), givenParamsOf(new Model("ridge")), "y", d, { features: { exclude: ["city"] } }, "test");
    expect(sdk.config).toEqual(ui.config);
    expect(sdk.input).toEqual(ui.input);
    expect(sdk.evalLabel).toEqual(ui.evalLabel);
    expect(sdk.blockers).toEqual(tr.blockers.value);
  });

  it("changed settings: parameters, task, protocol, seed, features, a validation dataset", async () => {
    tr.algorithmId.value = "gaussian_nb";
    tr.setParams("gaussian_nb", { varSmoothing: 1e-6 });
    tr.targetChoice.value = idOf(d, "count");
    tr.taskChoice.value = { mode: "manual", value: "classification" };
    tr.featureSelector.value = { mode: "include", explicit: [idOf(d, "x1"), idOf(d, "x2")], rules: [] };
    tr.protocol.value = { ...tr.protocol.value, kind: "stratified_kfold", nFolds: 4 };
    tr.trainSeed.value = "12";
    const ui = await tr.buildExperiment();
    const sdk = await prepareTraining(getAlgorithm("gaussian_nb"), givenParamsOf(new Model("gaussian_nb", { var_smoothing: 1e-6 })), "count", d, { task: "classification", features: { include: ["x1", "x2"] }, protocol: { kind: "stratified_kfold", n_folds: 4 }, seed: "12" }, "test");
    expect(sdk.config).toEqual(ui.config);
    expect(sdk.input).toEqual(ui.input);
    tr.validationMode.value = "dataset";
    tr.validationDatasetId.value = "valid";
    const uiV = await tr.buildExperiment();
    const vv = await Dataset.fromText(csv(20, 100), { name: "valid.csv" });
    const sdkV = await prepareTraining(getAlgorithm("gaussian_nb"), givenParamsOf(new Model("gaussian_nb", { var_smoothing: 1e-6 })), "count", d, { task: "classification", features: { include: ["x1", "x2"] }, seed: "12", validation_data: vv }, "test");
    // The joined dataset's id names the two datasets; the rest is the same.
    expect({ ...sdkV.config, protocol: { ...sdkV.config.protocol } }).toEqual(uiV.config);
    expect(sdkV.input.roles).toEqual(uiV.input.roles);
    expect(sdkV.input.dataset.rowIds).toEqual(uiV.input.dataset.rowIds);
    expect(sdkV.input.dataset.columns).toEqual(uiV.input.dataset.columns);
    expect(sdkV.evalLabel).toEqual(uiV.evalLabel);
  });
});

describe("the SDK's configuration files are read by No-Code", () => {
  it("Create Model › Upload (applyModelConfig) reads Model.saveConfig", async () => {
    const f = await new Model("ridge", { alpha_selection: "loo", alphas: [0.5, 2] }).saveConfig(path.join(tmp, "ridge"));
    const problems = tr.applyModelConfig(JSON.parse(fs.readFileSync(f, "utf8")) as ModelConfigFile);
    expect(problems).toEqual([]);
    expect(tr.algorithmId.value).toBe("ridge");
    expect(tr.paramsInForce(getAlgorithm("ridge"))).toEqual({ alphaSelection: "loo", alphas: [0.5, 2] });
  });

  it("Train › Upload training configuration (applyTrainingConfig) reads saveTrainingConfig", async () => {
    const p = await prepareTraining(getAlgorithm("ridge"), {}, "y", d, { features: { include: ["x1", "x2"] }, protocol: { kind: "kfold", n_folds: 3 }, seed: 4 }, "test");
    const cfg = JSON.parse(JSON.stringify(trainingConfigOf(p, {}))) as TrainingConfigFile;
    expect(tr.applyTrainingConfig(cfg)).toEqual([]);
    tr.algorithmId.value = "ridge";
    const ui = await tr.buildExperiment();
    expect(ui.config).toEqual(p.config);
    expect(ui.input).toEqual(p.input);
  });
});

function workspaceRoles() {
  return tr.trainData.value!.roles;
}
