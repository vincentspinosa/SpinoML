/**
 * Training: `model.train` builds the experiment as the core does and gives the engine's result; the options;
 * the preprocessing kept in the model file; the result's mapping; the pre-flight; the reference training files
 * reproduced.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { buildExperimentCore, experimentRolesCore } from "../../src/workflow/training";
import { taskInForce, trainBlockersCore, trainProblemsCore } from "../../src/workflow/preflight";
import { metricsReportFile, outputsFile } from "../../src/workflow/training-files";
import { runExperiment, type ExperimentResult } from "../../src/evaluation/protocol";
import { buildModelFile } from "../../src/evaluation/model-file";
import { predictNewData } from "../../src/predictions/predict";
import type { EngineExports } from "../../src/engine/types";
import { t } from "../../src/i18n/translate";
import type { SpinomlModelFile } from "../../src/models/bundle";
import { getAlgorithm } from "../../src/models/registry";
import type { FittedPipeline } from "../../src/pipeline/fitted";
import { Data, Dataset, DataScript, type SplitDatasets } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import * as pre from "../src/preprocessing/index";
import { IsolationForest, KMeans, LinearRegression, LogisticRegression, MLP, Model, Ridge, TrainedModel, TrainingResult } from "../src/models/index";
import { CancelledError, ColumnNotFoundError, DatasetNeedsFixingError, UnsupportedFormatError } from "../src/internal/errors";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";
import { tmpDir } from "./data-helpers";

/** The predictions, without the metrics nor the search for unusual rows. */
const ONLY = { metrics: false, extrapolation: false } as const;

let ex: EngineExports;
let tutorial: Dataset;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  tutorial = await Dataset.tutorial();
});
afterAll(() => SpinoML.close());
const fixtures = path.join(repoRoot, "tests/fixtures/files");
const dir = tmpDir("train");
const DEFAULT_PROTOCOL = { kind: "holdout" as const, test: 0.2, stratify: true, shuffle: true, nFolds: 5 };

/** Everything of a result except what depends on the clock. */
function comparable(r: ExperimentResult): unknown {
  const { timings: _t, ...rest } = r;
  return JSON.parse(JSON.stringify({ ...rest, splits: r.splits.map(({ fitMs: _f, ...s }) => s) }, (_k, v) => (typeof v === "bigint" ? v.toString() : v)));
}

/** The core's own sequence on a dataset handle: roles, task, buildExperimentCore, runExperiment. */
async function direct(d: Dataset, algorithmId: string, target: string | null, o: { params?: Record<string, unknown>; protocol?: Record<string, unknown>; seed?: string; validation?: Dataset; include?: string[]; task?: "regression" | "classification" } = {}) {
  const s = stateOf(d);
  const tid = target ? s.ds.columns.find((c) => c.meta.name === target)!.meta.id : null;
  const sel = o.include ? { mode: "include" as const, explicit: o.include.map((n) => s.ds.columns.find((c) => c.meta.name === n)!.meta.id), rules: [] } : { mode: "exclude" as const, explicit: [], rules: [] };
  const roles = experimentRolesCore(s.ds, s.roles, tid, sel);
  const task = taskInForce(tid ? s.ds.columns.find((c) => c.meta.id === tid)! : null, o.task ?? null);
  const b = await buildExperimentCore({ dataset: s.ds, roles, algorithmId, params: (o.params ?? {}) as never, task, protocol: { ...DEFAULT_PROTOCOL, ...(o.protocol ?? {}) } as never, seed: o.seed ?? "0", validation: o.validation ? stateOf(o.validation).ds : null });
  return { ...b, result: await runExperiment(ex, b.input, b.config) };
}

function csv(n: number): string {
  const lines = ["id,x1,x2,count,city,y,grp"];
  for (let i = 0; i < n; i++) lines.push([`P${i}`, (Math.sin(i * 0.7) * 10 + 50).toFixed(3), (Math.cos(i * 0.3) * 3).toFixed(3), String((i * 7) % 5), ["Paris", "Lyon", "Nice"][i % 3], (Math.sin(i * 0.7) * 2 + Math.cos(i * 0.3) + (i % 4) * 0.1).toFixed(3), `g${i % 6}`].join(","));
  return `${lines.join("\n")}\n`;
}

describe("train() is the training of the core", () => {
  it("defaults: the engine's result of the core's experiment (roles, task, holdout 20 %, seed 0)", async () => {
    const r = await new LogisticRegression().train("diagnosis", tutorial);
    const ref = await direct(tutorial, "logistic_regression", "diagnosis");
    expect(comparable(TrainingResult.resultOf(r))).toEqual(comparable(ref.result));
    expect(TrainingResult.preparedOf(r).config).toEqual(ref.config);
    expect(r.algorithmId).toBe("logistic_regression");
    expect(r.task).toBe("binary");
    expect(r.target).toBe("diagnosis");
    expect(r.features).toEqual(ref.result.featureNames);
    expect(r.labels).toEqual(ref.result.labels);
    expect(r.protocol).toEqual({ kind: "holdout", test: 0.2, stratify: true, shuffle: true, nFolds: 5, seed: "0" });
    expect(r.summary).toEqual(JSON.parse(JSON.stringify(ref.result.summary)));
    expect(r.nTrainRows).toBe(ref.result.final.nTrainRows);
    expect(r.history).toBeNull();
  });

  it("options: features, task, protocol, seed, baselines, permutation importance", async () => {
    const d = await Dataset.fromText(csv(80), { name: "c.csv" });
    const r = await new Ridge({ alpha: 0.5 }).train("y", d, { features: { include: ["x1", "x2", "count"] }, protocol: { kind: "kfold", nFolds: 4 }, seed: 7, baselines: false, permutationImportance: { nRepeats: 2 } });
    const ref = await direct(d, "ridge", "y", { params: { alpha: 0.5 }, include: ["x1", "x2", "count"], protocol: { kind: "kfold", nFolds: 4 }, seed: "7" });
    const p = TrainingResult.preparedOf(r);
    expect(p.config).toEqual({ ...ref.config, baselines: false, permutationImportance: { nRepeats: 2 } });
    expect(r.features).toEqual(["x1", "x2", "count"]);
    expect(r.splits.length).toBe(4);
    expect(r.outputs.map((o) => o.name)).toEqual(["out-of-fold", "test (repeat 1, fold 1)", "test (repeat 1, fold 2)", "test (repeat 1, fold 3)", "test (repeat 1, fold 4)"]);
    expect(r.permutationImportance).toMatchObject({ nRepeats: 2, features: ["x1", "x2", "count"] });
    // The documented properties of a TrainingResult that no test read.
    expect(r.converged === null || typeof r.converged === "boolean").toBe(true);
    expect(r.nTrainRows).toBe(80);
    expect(r.trainingProfile === null || typeof r.trainingProfile === "object").toBe(true);
    for (const sp of r.splits) {
      expect(sp.nTrain, "a fold of 4 trains on 3/4 of the 80 rows").toBe(60);
      expect(typeof sp.trainMetrics).toBe("object");
      expect(sp.nIter === null || typeof sp.nIter === "number").toBe(true);
      expect(sp.converged === null || typeof sp.converged === "boolean").toBe(true);
      expect(typeof sp.fitMs === "number" && sp.fitMs >= 0).toBe(true);
    }
    expect(comparable(TrainingResult.resultOf(r))).toEqual(comparable(await runExperiment(ex, ref.input, p.config)));
    // Whole numbers can be quantities or classes: a regressor or a classifier decides; the MLP does both, and asks.
    const count = { features: { include: ["x1", "x2"] } };
    expect((await new Ridge().train("count", d, count)).task).toBe("regression");
    await expect(new MLP({ epochs: 2 }).train("count", d, count)).rejects.toThrow(/Choose whether the target holds classes or quantities/);
    const c = await new LogisticRegression().train("count", d, { features: { exclude: ["id", "city", "grp", "y"] } });
    expect(c.task).toBe("multiclass");
    // Groups by name.
    const g = await new Ridge().train("y", d, { features: { include: ["x1", "x2"] }, protocol: { kind: "group_kfold", nFolds: 3, groupColumn: "grp" } });
    expect(g.protocol.groupColumn).toBe("grp");
  });

  it("a separate validation dataset: the predefined split, rows by their index in each dataset", async () => {
    const all = await Dataset.fromText(csv(90), { name: "all.csv" });
    const parts = (await pre.splitTrainTest(all, { test: 0.25 })) as SplitDatasets;
    const r = await new LinearRegression().train("y", parts.train, { validationData: parts.test!, features: { include: ["x1", "x2"] } });
    const ref = await direct(parts.train, "linear_regression", "y", { include: ["x1", "x2"], validation: parts.test! });
    expect(comparable(TrainingResult.resultOf(r))).toEqual(comparable(ref.result));
    expect(Object.keys(r.summary)).toEqual(expect.arrayContaining(["test"]));
    const ev = r.splits[0]!.evals.find((e) => e.name === "validation")!;
    expect(ev.rowIndexes).toEqual(stateOf(parts.test!).ds.rowIds.map((_, i) => i));
    expect(r.outputs[0]!.name).toBe("validation");
    await expect(new LinearRegression().train("y", parts.train, { validationData: parts.test!, protocol: { kind: "kfold" } })).rejects.toThrow(/not both/);
  });

  it("a training configuration applied first: explicit options win; messages in warnings", async () => {
    const d = await Dataset.fromText(csv(80), { name: "c.csv" });
    const r1 = await new Ridge().train("y", d, { features: { include: ["x1", "x2"] }, protocol: { kind: "kfold", nFolds: 3 }, seed: "5" });
    const f = await r1.saveTrainingConfig(path.join(dir, "cfg"));
    const r2 = await new Ridge().train(undefined, d, { config: f });
    expect(TrainingResult.preparedOf(r2).config).toEqual(TrainingResult.preparedOf(r1).config);
    expect(r2.warnings[0]).toBe("Training configuration loaded.");
    const r3 = await new Ridge().train(undefined, d, { config: f, seed: 9, features: { include: ["x1"] } });
    expect(r3.protocol.seed).toBe("9");
    expect(r3.features).toEqual(["x1"]);
    const other = await Dataset.fromText(csv(80).replace("x2", "z2"), { name: "o.csv" });
    const r4 = await new Ridge().train(undefined, other, { config: f });
    expect(r4.warnings[0]).toBe("Training configuration loaded; not found: feature(s) x2.");
    await expect(new Ridge().train("y", d, { config: path.join(fixtures, "script.json") })).rejects.toBeInstanceOf(UnsupportedFormatError);
  });

  it("refusals: the core's blockers, unknown columns and options, data that needs fixing", async () => {
    const d = await Dataset.fromText(csv(40), { name: "c.csv" });
    await expect(new Ridge().train("nope", d)).rejects.toBeInstanceOf(ColumnNotFoundError);
    await expect(new Ridge().train(99, d)).rejects.toThrow(/outside the dataset/);
    await expect(new Ridge().train(null, d)).rejects.toThrow(/Choose the column to predict/);
    await expect(new Ridge().train("y", d)).rejects.toThrow(/The models need numbers: “city”, “grp” are not numeric/);
    // K-means learns without a target: the one given is only compared with the groups.
    expect((await new KMeans({ nClusters: 2 }).train("y", d, { features: { include: ["x1"] } })).target).toBeNull();
    await expect(new Ridge().train("y", d, { features: { include: ["x1"], exclude: ["x2"] } } as never)).rejects.toThrow(/not both/);
    await expect(new Ridge().train("y", d, { features: { include: ["y"] } })).rejects.toThrow(/cannot be a feature/);
    await expect(new Ridge().train("y", d, { protocl: {} } as never)).rejects.toThrow(/did you mean "protocol"/);
    await expect(new Ridge().train("y", d, { protocol: { kind: "kfld" } as never })).rejects.toThrow(/did you mean "kfold"/);
    await expect(new Ridge().train("y", d, { seed: "x" })).rejects.toThrow(/digits/);
    const nf = await Dataset.fromText("a,b\n1,2\n3,4,5\n", { raggedPolicy: "reject" });
    await expect(new Ridge().train("b", nf)).rejects.toBeInstanceOf(DatasetNeedsFixingError);
    await expect(new Ridge().train("y", d, { features: { include: ["x1"] }, protocol: { kind: "group_kfold" } })).rejects.toThrow(/column of the groups/);
    await expect(new Ridge().train("y", d, { features: { include: ["x1"] }, protocol: { kind: "temporal" } })).rejects.toThrow(/column of the dates/);
    await expect(new MLP({ warmupStartFactor: 0.5 }).train("y", d, { features: { include: ["x1"] } })).rejects.toThrow(/would change nothing.*warmupEpochs/);
    await expect(new MLP({ classificationLoss: "focal" }).train("y", d, { features: { include: ["x1"] } })).rejects.toThrow(/use loss/);
    await expect(new Ridge().search("y", d, { spase: {} } as never)).rejects.toThrow(/did you mean "spaces"/);
  });
});

describe("preprocessing kept with the model", () => {
  it("a script (data as imported) is refitted in each training part and goes into the model file", async () => {
    const sc = new DataScript("prep").add("impute_simple", { columns: ["x1"], strategy: "median" }).add("one_hot", { columns: ["city"] }).add("drop_columns", { columns: ["id", "grp"] }).add("scale_standard", { columns: ["x1", "x2"] });
    const d = await Dataset.fromText(csv(80), { name: "c.csv" });
    const r = await new Ridge().train("y", d, { script: sc });
    const res = TrainingResult.resultOf(r);
    expect(res.final.fittedPipeline!.steps.map((s) => s.opId)).toEqual(["impute_simple", "one_hot", "drop_columns", "scale_standard"]);
    expect(r.model.embeddedPreprocessing).toBe(true);
    // The engine's run of the same input.
    const p = TrainingResult.preparedOf(r);
    expect(comparable(res)).toEqual(comparable(await runExperiment(ex, p.input, p.config)));
    expect(p.input.pipeline!.steps.map((s) => s.opId)).toEqual(["impute_simple", "one_hot", "drop_columns", "scale_standard"]);
    // A dataset prepared before keeps its steps, and the script comes after them.
    const processed = await pre.scaleStandard(d, { columns: ["x1"] });
    const both = await new Ridge().train("y", processed, { script: sc });
    expect((both.model.toJSON() as { details: { fittedPipeline: { steps: Array<{ opId: string }> } } }).details.fittedPipeline.steps.map((s) => s.opId)).toEqual(["scale_standard", "impute_simple", "one_hot", "drop_columns", "scale_standard"]);
    expect((await both.model.predict(d)).predictions).toEqual((await both.model.predict(processed)).predictions);
    const split = new DataScript().add("scale_standard", { columns: ["x1"] });
    split.output = { mode: "train_test" };
    await expect(new Ridge().train("y", d, { script: split })).rejects.toThrow(/keeps the whole dataset/);
  });

  it("without a script: the dataset's chain goes into the model file (the core's preprocessingOf); raw data gives the processed rows' predictions", async () => {
    const raw = await Dataset.fromText(csv(90), { name: "raw.csv" });
    const sc = new DataScript().add("drop_columns", { columns: ["id", "grp"] }).add("impute_simple", { columns: ["x1"], strategy: "median" }).add("one_hot", { columns: ["city"] }).add("scale_standard", { columns: ["x1", "x2"] });
    sc.output = { mode: "train_test" };
    const parts = (await sc.run(raw)) as SplitDatasets;
    const r = await new Ridge().train("y", parts.train, { protocol: { kind: "none" } });
    const chain = stateOf(parts.train).prep;
    if (chain?.kind !== "fitted") throw new Error("chain");
    const res = TrainingResult.resultOf(r);
    expect(res.final.fittedPipeline).toBeNull();
    const file = TrainedModel.fileOf(r.model);
    expect((file.details!.fittedPipeline as unknown as FittedPipeline).steps).toEqual(JSON.parse(JSON.stringify(chain.fitted.steps)));
    const ref = await buildModelFile(res, { inputColumns: stateOf(parts.train).ds.columns.filter((c) => res.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) })), fittedPipeline: chain.fitted });
    const noClock = (f: SpinomlModelFile) => ({ ...f, payloadDigest: "", details: { ...f.details!, createdAt: "" } });
    expect(noClock(file)).toEqual(noClock(ref));
    expect(r.preprocessing).toEqual({ steps: 4, unknownReason: null });
    // As the core's unit test: the test part (processed, no replay) and the raw rows (replayed) agree.
    const skip: SpinomlModelFile = { ...file, details: { ...file.details!, fittedPipeline: null } };
    const onTest = await predictNewData(ex, skip, stateOf(parts.test!).ds, ONLY);
    const onRaw = await predictNewData(ex, file, stateOf(raw).ds, ONLY);
    expect(onRaw.embeddedPreprocessing).toBe(true);
    const byRow = new Map(onRaw.rowIds.map((id, i) => [id, onRaw.predictions[i]]));
    const rawIds = stateOf(parts.test!).ds.rowIds;
    expect(rawIds.map((id) => byRow.get(id))).toEqual(onTest.predictions);
  });

  it("a preparation that cannot be kept (steps, then a join): said in warnings; a join of data as imported is a new table", async () => {
    const a = await Dataset.fromText("k,x\n1,10\n2,20\n3,30\n4,40\n5,50\n6,60\n7,70\n8,80\n9,90\n10,100\n", { name: "a.csv" });
    const b = await Dataset.fromText("k,y\n1,1.5\n2,2.1\n3,3.9\n4,4.2\n5,5.1\n6,6.3\n7,6.8\n8,8.4\n9,9.1\n10,10.2\n", { name: "b.csv" });
    const joined = async (sc: DataScript) => new LinearRegression().train("y", (await Data.run(sc.add("join", { inputs: ["A", "B"], how: "inner", leftKeys: ["k"], rightKeys: ["k"] }), [a, b])) as Dataset, { protocol: { kind: "none" } });
    const r = await joined(new DataScript().add("scale_minmax", { columns: ["x"], inputs: ["A"], fitOn: "all" }));
    const reason = "other steps (scale_minmax) prepared the data before several datasets were put together";
    expect(r.warnings).toContain(t("training.prepUnknown", { reason }));
    expect(r.preprocessing.unknownReason).toBe(reason);
    expect(r.model.embeddedPreprocessing).toBe(false);
    const plain = await joined(new DataScript());
    expect(plain.preprocessing.unknownReason).toBeNull();
    expect(plain.warnings).not.toContain(t("training.prepUnknown", { reason }));
  });

  it("the reference training files: the same metrics, outputs and model", async () => {
    const parts = (await Data.run(path.join(fixtures, "script.json"), tutorial)) as SplitDatasets;
    for (const alg of ["logistic_regression", "random_forest_classifier", "mlp"]) {
      const referenceModel = JSON.parse(fs.readFileSync(path.join(fixtures, `${alg}_model.json`), "utf8")) as SpinomlModelFile;
      const model = new Model(alg, {});
      const r = await model.train(undefined, parts.train, { config: path.join(fixtures, `${alg}_training-config.json`) });
      const res = TrainingResult.resultOf(r);
      const metrics = metricsReportFile(res, {});
      const referenceMetrics = JSON.parse(fs.readFileSync(path.join(fixtures, `${alg}_metrics.json`), "utf8"));
      const noTime = (m: { splits: Array<Record<string, unknown>> }) => ({ ...m, splits: m.splits.map(({ fitMs: _f, ...s }) => s) });
      expect(noTime(JSON.parse(JSON.stringify(metrics))), alg).toEqual(noTime(referenceMetrics));
      expect(JSON.parse(JSON.stringify(outputsFile(res, {}))), alg).toEqual(JSON.parse(fs.readFileSync(path.join(fixtures, `${alg}_outputs.json`), "utf8")));
      const mine = r.model.toJSON() as unknown as SpinomlModelFile;
      // The files were saved by 1.0.0: a later version writes its own number, and everything else must be the same.
      const strip = (f: SpinomlModelFile) => ({ ...f, payloadDigest: "", details: { ...f.details!, createdAt: "", timings: null, engineId: "", spinomlVersion: "" } });
      expect(strip(mine), alg).toEqual(strip(referenceModel));
    }
  });
});

describe("TrainingResult", () => {
  it("MLP: epochs reported, loss history; progress events", async () => {
    const d = await Dataset.fromText(csv(60), { name: "c.csv" });
    const events: string[] = [];
    let epochs = 0;
    const run = new MLP({ epochs: 6 }).train("y", d, { features: { include: ["x1", "x2"] }, protocol: { kind: "none" }, onProgress: () => events.push("cb") });
    run.on("progress", () => events.push("p")).on("epoch", () => epochs++);
    const r = await run;
    expect(run.state).toBe("completed");
    expect(r.history!.loss.length).toBe(6);
    expect(r.history!.loss).toEqual(r.introspection!.lossHistory);
    expect(events).toContain("p");
    expect(events).toContain("cb");
    expect(epochs).toBeGreaterThan(0);
  });

  it("outputs and splits are the core's outputs file with row indexes; unsupervised training", async () => {
    const d = await Dataset.fromText(csv(60), { name: "c.csv" });
    const r = await new KMeans({ nClusters: 3 }).train(null, d, { features: { include: ["x1", "x2"] } });
    const res = TrainingResult.resultOf(r);
    const of = outputsFile(res, {});
    expect(r.outputs.map((o) => o.predictions)).toEqual(of.sets.map((s) => Array.from(s.predictions)));
    expect(r.outputs[0]!.rowIndexes).toEqual(of.sets[0]!.rowIds.map((id) => stateOf(d).ds.rowIds.indexOf(id)));
    expect(r.task).toBe("clustering");
    expect(r.target).toBeNull();
  });

  it("toDataset: the held-out rows with their predictions, or every row of a model without a target", async () => {
    const feats = { include: ["radius_mean", "texture_mean", "area_mean"] };
    const source = tutorial.rows();
    // With a target: the test rows only, in the outputs' order; the new columns are not features.
    const r = await new LogisticRegression().train("diagnosis", tutorial, { features: feats });
    const d = await r.toDataset();
    const o = r.outputs[0]!;
    expect(d.nRows).toBe(o.rowIndexes.length);
    d.rows().forEach((row, k) => {
      expect(row.radius_mean).toBe(source[o.rowIndexes[k]!]!.radius_mean);
      expect(row.predicted_diagnosis).toBe(r.labels![o.predictions[k]!]);
      expect([row.proba_B, row.proba_M]).toEqual(o.proba![k]);
      expect(row.prediction_set).toBe("test");
    });
    for (const c of ["predicted_diagnosis", "proba_B", "proba_M", "prediction_set"]) expect(d.roles[c]).toBe("exclude");
    expect(d.roles.diagnosis).toBe(tutorial.roles.diagnosis);
    await expect((await new Ridge().train("area_mean", tutorial, { features: { include: ["radius_mean"] }, protocol: { kind: "none" } })).toDataset()).rejects.toThrow(/no held-out predictions/);
    // Without a target: every row in the data's order, and the same labels as predicting those rows.
    const k = await new KMeans({ nClusters: 3 }).train(null, tutorial, { features: feats, protocol: { kind: "holdout" } });
    const c = await k.toDataset();
    expect(c.rows().map((x) => x.id)).toEqual(source.map((x) => x.id));
    const p = await k.model.predict(tutorial);
    expect(c.rows().map((x) => Number(x.cluster))).toEqual(p.predictions.map(Number));
    expect(new Set(c.rows().map((x) => x.prediction_set))).toEqual(new Set(["train", "test"]));
    const iso = await new IsolationForest().train(null, tutorial, { features: feats });
    const a = (await iso.toDataset()).rows();
    const ip = await iso.model.predict(tutorial);
    expect(a.map((x) => x.anomaly)).toEqual(ip.predictions.map((v) => Number(v) === -1));
    a.forEach((x, i) => expect(Number(x.anomaly_score)).toBeCloseTo(ip.scores![i]!, 12));
    // A column of the same name in the data is kept, the new one renamed.
    const again = await (await new KMeans({ nClusters: 2 }).train(null, c, { features: feats })).toDataset();
    expect(again.columns.map((x) => x.name)).toEqual(expect.arrayContaining(["cluster", "cluster_2"]));
  });

  it("cancel: the run rejects with CancelledError and its state is cancelled", async () => {
    const d = await Dataset.fromText(csv(200), { name: "c.csv" });
    const run = new MLP({ epochs: 3000, hiddenLayers: [64, 64] }).train("y", d, { features: { include: ["x1", "x2"] }, protocol: { kind: "none" } });
    await new Promise<void>((res) => run.on("epoch", () => res()));
    await run.cancel();
    await expect(run).rejects.toBeInstanceOf(CancelledError);
    expect(run.state).toBe("cancelled");
    // The pool goes on.
    expect((await new Ridge().train("y", d, { features: { include: ["x1"] } })).task).toBe("regression");
  });
});

describe("Model.preflight", () => {
  it("the core's pre-flight: blockers, the problems of the dataset, the memory estimate", async () => {
    const d = await Dataset.fromText(csv(40).replace(/\n(P3,)[^,]*/, "\n$1"), { name: "c.csv" });
    const pf = await new Ridge().preflight("y", d);
    const s = stateOf(d);
    const tid = s.ds.columns.find((c) => c.meta.name === "y")!.meta.id;
    const roles = experimentRolesCore(s.ds, s.roles, tid, { mode: "exclude", explicit: [], rules: [] });
    const feats = Object.entries(roles).filter(([, r]) => r === "feature").map(([k]) => k);
    const spec = getAlgorithm("ridge");
    expect(pf.blockers).toEqual(trainBlockersCore({ fromScript: false, algorithm: spec, targetId: tid, task: "regression", featureIds: feats, nonNumeric: s.ds.columns.filter((c) => feats.includes(c.meta.id) && !["Integer", "Float", "Boolean"].includes(c.meta.storedType)) }));
    expect(pf.datasetProblems).toEqual(trainProblemsCore(s.ds, ex, { features: feats, target: tid, scaleSensitive: !!spec.scaleSensitive }).map((p) => ({ id: p.id, text: p.text })));
    expect(pf.ok).toBe(false);
    expect(pf.task).toBe("regression");
    expect(pf.memory.warning).toBeNull();
    const ok = await Model.preflight("y", d, { model: "ridge", features: { include: ["x1", "x2"] } });
    expect(ok.ok).toBe(true);
  });
});

describe("the experiment.run job", () => {
  it("each run is one job on the pool (no main-thread engine run)", async () => {
    const before = workerPool().stats.completed;
    await new Ridge().train("y", await Dataset.fromText(csv(40), { name: "c.csv" }), { features: { include: ["x1"] } });
    expect(workerPool().stats.completed).toBe(before + 1);
  });
});

// Seed 0, and the refusals with the core's wording.
describe("seed 0 and the refusals", () => {
  it("seed 0 is used as 0, not replaced by the default seed", async () => {
    const d = await Dataset.fromText(csv(80), { name: "c.csv" });
    const opts = (seed: number) => ({ features: { include: ["x1", "x2"] }, protocol: { kind: "holdout" as const, test: 0.25 }, seed, baselines: false });
    const a = await new Ridge().train("y", d, opts(0));
    const b = await new Ridge().train("y", d, opts(0));
    const c = await new Ridge().train("y", d, opts(1));
    expect(a.outputs).toEqual(b.outputs);
    expect(a.outputs[0]!.rowIndexes).not.toEqual(c.outputs[0]!.rowIndexes);
    const ref = await direct(d, "ridge", "y", { include: ["x1", "x2"], protocol: { kind: "holdout", test: 0.25 }, seed: "0" });
    expect(comparable(TrainingResult.resultOf(a))).toEqual(comparable(await runExperiment(ex, ref.input, { ...ref.config, baselines: false })));
  });

  it("missing values and a target with one class are refused with a clear message", async () => {
    const holed = await Dataset.fromText("x1,x2,y\n1,2,3\n,4,5\n2,1,4\n3,3,6\n4,5,7\n", { name: "h.csv" });
    await expect(new Ridge().train("y", holed, { task: "regression" })).rejects.toThrow(/missing/i);
    const one = await Dataset.fromText("x1,x2,y\n1,2,a\n2,4,a\n3,1,a\n4,3,a\n5,5,a\n", { name: "o.csv" });
    await expect(new LogisticRegression().train("y", one)).rejects.toThrow(/class/i);
  });
});
