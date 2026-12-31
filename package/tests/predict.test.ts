/**
 * Prediction: the core's prediction on new rows, the row selection (Python slices exactly), the preprocessing
 * replayed once, the output object and its files, several models and their comparison, prediction runs, and the
 * reference predictions.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileToRun, newPredictionsCsv, predictionOutputs, predictionRunFileCore, runModels } from "../../src/workflow/predict";
import type { EngineExports } from "../../src/engine/types";
import { comparePredictions } from "../../src/predictions/compare-new-data";
import { predictNewData } from "../../src/predictions/predict";
import { readArtifact } from "../../src/registry/formats";
import { subsetRows } from "../../src/workflow/script-run";
import { Data, Dataset, DataScript, type SplitDatasets } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { IsolationForest, KMeans, LinearRegression, LogisticRegression, Model, PredictionRun, Ridge, TrainedModel, compareModels, predictMany, type ModelOutput } from "../src/models/index";
import { resolveRowSelection } from "../src/models/row-selection";
import { OptionError, RowSelectionError, SchemaMismatchError } from "../src/internal/errors";
import { sha256Hex } from "../src/runtime/fs";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

let ex: EngineExports;
let tutorial: Dataset;
let parts: SplitDatasets;
const fixtures = path.join(repoRoot, "tests/fixtures/files");
const dir = tmpDir("predict");
const ALGS = ["logistic_regression", "random_forest_classifier", "mlp"] as const;

function csv(n: number, offset = 0): string {
  const lines = ["id,x1,x2,city,y"];
  for (let i = offset; i < n + offset; i++) lines.push([`P${i}`, i % 7 === 3 ? "" : (Math.sin(i * 0.7) * 10 + 50).toFixed(3), (Math.cos(i * 0.3) * 3).toFixed(3), ["Paris", "Lyon", "Nice"][i % 3], (Math.sin(i * 0.7) * 2 + Math.cos(i * 0.3) + (i % 4) * 0.1).toFixed(3)].join(","));
  return `${lines.join("\n")}\n`;
}

beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  tutorial = await Dataset.tutorial();
  parts = (await Data.run(path.join(fixtures, "script.json"), tutorial)) as SplitDatasets;
});
afterAll(() => SpinoML.close());

describe("row selection", () => {
  it("slices: Python's list(range(n))[start:stop:step] exactly (2000 cases); empty refused", () => {
    const { cases } = JSON.parse(fs.readFileSync(path.join(fixtures, "row-selection-slices.json"), "utf8")) as { cases: Array<[number, number | null, number | null, number | null, number[]]> };
    let checked = 0;
    for (const [n, start, stop, step, expected] of cases) {
      const sel = { start, stop, step };
      if (!expected.length) expect(() => resolveRowSelection(sel, n), JSON.stringify([n, sel])).toThrow(RowSelectionError);
      else expect(resolveRowSelection(sel, n), JSON.stringify([n, sel])).toEqual(expected);
      checked++;
    }
    expect(checked).toBe(2000);
    expect(() => resolveRowSelection({ step: 0 }, 5)).toThrow(/cannot be 0/);
    expect(() => resolveRowSelection({ start: 1.5 }, 5)).toThrow(/integer/);
    expect(() => resolveRowSelection({ begin: 1 } as never, 5)).toThrow(/Unknown row selection key "begin"/);
  });

  it("lists: negatives from the end, duplicates kept in order, out of range and empty refused; null is every row", () => {
    expect(resolveRowSelection([0, -1, 2, 2, -5], 5)).toEqual([0, 4, 2, 2, 0]);
    expect(() => resolveRowSelection([5], 5)).toThrow(/outside the dataset/);
    expect(() => resolveRowSelection([-6], 5)).toThrow(RowSelectionError);
    expect(() => resolveRowSelection([], 5)).toThrow(/Empty selection/);
    expect(() => resolveRowSelection([1.2], 5)).toThrow(/integer/);
    expect(resolveRowSelection(null, 3)).toEqual([0, 1, 2]);
    expect(() => resolveRowSelection(null, 0)).toThrow(RowSelectionError);
  });
});

describe("the reference predictions", () => {
  it("the reference models predict the validation part: the predictions CSV is the reference one, byte for byte; the model files are unchanged", async () => {
    for (const alg of ALGS) {
      const f = path.join(fixtures, `${alg}_model.json`);
      const sha = sha256Hex(fs.readFileSync(f));
      const m = await Model.load(f);
      const o = await m.predict(parts.validation!);
      const csvF = await o.saveCsv(path.join(dir, `${alg}_predictions`));
      expect(fs.readFileSync(csvF, "utf8"), alg).toBe(fs.readFileSync(path.join(fixtures, `${alg}_predictions.csv`), "utf8"));
      expect(o.metadata.preprocessing).toEqual({ mode: "skip", why: "same_run", columns: [] });
      expect(sha256Hex(fs.readFileSync(f))).toBe(sha);
      // The data as imported: the preprocessing is replayed, the validation rows get the same predictions.
      const raw = await m.predict(tutorial);
      expect(raw.metadata.preprocessing!.mode).toBe("apply");
      expect(raw.embeddedPreprocessing).toBe(true);
      const byIndex = new Map(raw.rowIndexes.map((r, k) => [stateOf(tutorial).ds.rowIds[r]!, raw.predictions[k]]));
      expect(stateOf(parts.validation!).ds.rowIds.map((id) => byIndex.get(id))).toEqual(o.predictions);
    }
  });
});

describe("one model (A, B)", () => {
  it("equals predictNewData on every row; the output's fields, identity and metadata (no absolute path)", async () => {
    const m = await Model.load(path.join(fixtures, "logistic_regression_model.json"));
    const o = await m.predict(parts.validation!);
    const file = TrainedModel.fileOf(m);
    const ref = await predictNewData(ex, fileToRun(file, "skip"), stateOf(parts.validation!).ds);
    expect(o.predictions).toEqual(ref.predictions);
    expect(o.proba).toEqual(ref.rowIds.map((_, i) => ref.proba!.slice(i * 2, i * 2 + 2)));
    expect([o.classLabels, o.thresholdApplied, o.positiveClass]).toEqual([ref.classLabels, ref.thresholdApplied, ref.positiveClass]);
    expect(o.extrapolation!.flagged).toEqual(ref.extrapolation!.flagged);
    expect(o.extrapolation!.summary).toEqual({ rowsOutOfRange: ref.extrapolation!.summary.rowsOutOfRange, rowsBeyondP99: ref.extrapolation!.summary.rowsBeyondP99, perFeature: ref.extrapolation!.summary.perFeature });
    expect(o.metrics.status).toBe("computed");
    expect(Object.fromEntries(Object.entries(o.metrics.values!).map(([k, v]) => [k, v.value]))).toEqual(Object.fromEntries(ref.metrics!.metrics.map((x) => [x.id, x.value])));
    expect(o.rowIndexes).toEqual(stateOf(parts.validation!).ds.rowIds.map((_, i) => i));
    expect(o.droppedRows).toEqual([]);
    expect(o.modelIdentity).toEqual({ fileName: "logistic_regression_model.json", modelType: "logistic_regression", modelFingerprint: `sha256:${sha256Hex(fs.readFileSync(path.join(fixtures, "logistic_regression_model.json")))}` });
    expect(o.metadata).toMatchObject({ datasetFingerprint: parts.validation!.fingerprint, datasetFileName: "breast-cancer-dataset.csv", seed: "0", threshold: 0.5, rowSelection: null });
    expect(JSON.stringify(o.metadata)).not.toContain(repoRoot);
    // Plain data: the JSON round trip gives the same object.
    expect(JSON.parse(JSON.stringify({ ...o }))).toEqual({ ...o });
    expect(Object.keys(o)).not.toContain("saveCsv");
    // Files: the predictions CSV and the outputs.
    expect(fs.readFileSync(await o.saveCsv(path.join(dir, "p.csv")), "utf8")).toBe(newPredictionsCsv(ref));
    const outF = await o.saveOutputs(path.join(dir, "o"));
    expect(JSON.parse(fs.readFileSync(outF, "utf8"))).toEqual(JSON.parse(JSON.stringify(predictionOutputs(file, ref, stateOf(parts.validation!).ds))));
    expect(readArtifact(fs.readFileSync(outF, "utf8"), ["training"]).items[0]!.format).toBe("spinoml-model-outputs");
  });

  it("a selection: the rows in its order (duplicates kept), metrics on those rows only, the CSV of those rows", async () => {
    const d = await Dataset.fromText(csv(60), { name: "d.csv" });
    const r = await new Ridge().train("y", d, { features: { include: ["x2"] }, protocol: { kind: "none" } });
    const sel = [5, -1, 5, 0];
    const o = await r.model.predict(d, sel);
    expect(o.rowIndexes).toEqual([5, 59, 5, 0]);
    const all = await r.model.predict(d);
    expect(o.predictions).toEqual([all.predictions[5], all.predictions[59], all.predictions[5], all.predictions[0]]);
    // Metrics: the same code on the selected rows (here: a dataset holding them gives the same values).
    const st = stateOf(d).ds;
    const only = await subsetRows(st, [st.rowIds[0]!, st.rowIds[5]!, st.rowIds[59]!], "sub");
    const onRows = await predictNewData(ex, TrainedModel.fileOf(r.model), { ...only, rowIds: [st.rowIds[5]!, st.rowIds[59]!, st.rowIds[5]!, st.rowIds[0]!], columns: only.columns.map((c) => ({ ...c, values: [1, 2, 1, 0].map((k) => (c.values as unknown[])[k]) as never, valid: [1, 2, 1, 0].map((k) => c.valid[k]!) })) });
    expect(o.metrics.n).toBe(4);
    expect(Object.fromEntries(Object.entries(o.metrics.values!).map(([k, v]) => [k, v.value]))).toEqual(Object.fromEntries(onRows.metrics!.metrics.map((x) => [x.id, x.value])));
    expect(o.metadata.rowSelection).toEqual(sel);
    expect(fs.readFileSync(await o.saveCsv(path.join(dir, "sel.csv")), "utf8").trim().split("\n").length).toBe(5);
    const sl = await r.model.predict(d, { start: -3 });
    expect(sl.rowIndexes).toEqual([57, 58, 59]);
    await expect(r.model.predict(d, [60])).rejects.toBeInstanceOf(RowSelectionError);
    await expect(r.model.predict(d, { start: 5, stop: 2 })).rejects.toThrow(/Empty selection/);
    // Unavailable values stay null (never 0); no target in the data: no_ground_truth.
    const noY = await Dataset.fromText(csv(10).split("\n").map((l) => l.split(",").slice(0, 4).join(",")).join("\n"), { name: "noy.csv" });
    const n = await r.model.predict(noY);
    expect(n.metrics).toEqual({ status: "no_ground_truth", reason: "The data has no column “y” (the target): no metrics.", n: null, values: null });
    for (const v of Object.values(all.metrics.values!)) if (v.value === null) expect(v.note === null || typeof v.note === "string").toBe(true);
  });

  it("rows: a step that changes the training rows is not replayed on new rows (the core's rule): every selected row is predicted", async () => {
    const raw = await Dataset.fromText(csv(60), { name: "raw.csv" });
    const sc = new DataScript().add("drop_rows_missing", { columns: ["x1"] });
    sc.output = { mode: "train_test" };
    const p = (await sc.run(raw)) as SplitDatasets;
    const r = await new LinearRegression().train("y", p.train, { features: { include: ["x2"] }, protocol: { kind: "none" } });
    const o = await r.model.predict(raw, [0, 3, 4, 10], { dataState: "raw" });
    expect(o.metadata.preprocessing).toMatchObject({ mode: "apply", why: "training_data" });
    expect(o.rowIndexes).toEqual([0, 3, 4, 10]);
    expect(o.droppedRows).toEqual([]);
    expect(o.warnings).toContain('Step "Drop rows with missing values" changes training rows only; skipped on new data.');
  });

  it("the preprocessing replayed once: the core's four cases, and dataState when SpinoML cannot tell", async () => {
    const raw = await Dataset.fromText(csv(80), { name: "raw.csv" });
    const sc = new DataScript().add("drop_columns", { columns: ["id"] }).add("impute_simple", { columns: ["x1"], strategy: "median" }).add("one_hot", { columns: ["city"] }).add("scale_standard", { columns: ["x1", "x2"] });
    sc.output = { mode: "train_test" };
    const p = (await sc.run(raw)) as SplitDatasets;
    const r = await new Ridge().train("y", p.train, { protocol: { kind: "none" } });
    // Same run: skip. Raw columns: apply. A prepared file read again: nothing says with which values, unless the caller does.
    expect((await r.model.predict(p.test!)).metadata.preprocessing).toEqual({ mode: "skip", why: "same_run", columns: [] });
    expect((await r.model.predict(await Dataset.fromText(csv(20, 200), { name: "new.csv" }))).metadata.preprocessing!.mode).toBe("apply");
    const again = await Dataset.load(await p.test!.toCsv(path.join(dir, "again.csv")));
    await expect(r.model.predict(again)).rejects.toThrow(/looks already prepared: the data has columns that only the preparation makes/);
    expect((await r.model.predict(again, null, { dataState: "preprocessed" })).predictions).toEqual((await r.model.predict(p.test!)).predictions);
    // Only scaling: the same columns before and after. A few values say nothing.
    const only = new DataScript().add("scale_standard", { columns: ["x2"] });
    only.output = { mode: "train_test" };
    const q = (await only.run(raw)) as SplitDatasets;
    const r2 = await new Ridge().train("y", q.train, { features: { include: ["x2"] }, protocol: { kind: "none" } });
    const file = await Dataset.load(await q.test!.toCsv(path.join(dir, "file.csv")));
    await expect(r2.model.predict(file)).rejects.toThrow(/cannot tell .* Give dataState/);
    expect((await r2.model.predict(file, null, { dataState: "preprocessed" })).metadata.preprocessing).toMatchObject({ mode: "skip", why: "dataState" });
    const a = await r2.model.predict(file, null, { dataState: "raw" });
    expect(a.metadata.preprocessing).toMatchObject({ mode: "apply", why: "dataState" });
    await expect(r2.model.predict(file, null, { dataState: "cooked" as never })).rejects.toBeInstanceOf(OptionError);
  });

  it("checks: the core's schema check, threshold for binary only, options", async () => {
    const d = await Dataset.fromText(csv(60), { name: "d.csv" });
    const r = await new Ridge().train("y", d, { features: { include: ["x2"] }, protocol: { kind: "none" } });
    const missing = await Dataset.fromText("x1,y\n1,2\n3,4\n", { name: "m.csv" });
    await expect(r.model.predict(missing)).rejects.toBeInstanceOf(SchemaMismatchError);
    await expect(r.model.predict(d, null, { threshold: 0.3 })).rejects.toThrow(/binary classification only/);
    await expect(r.model.predict(d, null, { treshold: 0.3 } as never)).rejects.toThrow(/unknown option "treshold"/);
    const lr = await new LogisticRegression().train("diagnosis", tutorial);
    const t = await lr.model.predict(tutorial, { stop: 50 }, { threshold: 0.9, seed: 4 });
    expect([t.thresholdApplied, t.metadata.threshold, t.metadata.seed]).toEqual([0.9, 0.9, "4"]);
    expect(t.metadata.datasetFileName).toBe("breast-cancer-dataset.csv");
  });

  it("each model family's output: k-means, isolation forest", async () => {
    const opts = { features: { exclude: ["id", "diagnosis"] }, protocol: { kind: "none" as const } };
    const km = await (await new KMeans({ nClusters: 3 }).train(null, tutorial, opts)).model.predict(tutorial, [0, 1]);
    expect([km.predictions.every(Number.isInteger), km.proba, km.metrics.status]).toEqual([true, null, "not_applicable"]);
    const iso = await (await new IsolationForest().train(null, tutorial, opts)).model.predict(tutorial, [0, 1]);
    expect(iso.scores!.length).toBe(2);
    expect(iso.predictions.every((p) => p === 1 || p === -1)).toBe(true);
  });
});

describe("predictions as a dataset", () => {
  it("the selected rows as given, with the predictions; usable and written like any dataset", async () => {
    const r = await new LogisticRegression().train("diagnosis", tutorial, { features: { include: ["radius_mean", "texture_mean"] } });
    const o = await r.model.predict(tutorial, [5, 2, 40]);
    const d = await o.toDataset();
    const rows = d.rows();
    expect(rows.map((x) => x.id)).toEqual([5, 2, 40].map((i) => tutorial.rows()[i]!.id));
    expect(rows.map((x) => x.predicted_diagnosis)).toEqual(o.predictions);
    expect(rows.map((x) => [x.proba_B, x.proba_M])).toEqual(o.proba);
    expect(rows.map((x) => x.extrapolation)).toEqual(o.extrapolation!.flagged);
    expect(d.roles.predicted_diagnosis).toBe("exclude");
    const back = await Dataset.load(await d.toCsv(path.join(dir, "with_predictions.csv")));
    expect(back.rows().map((x) => x.predicted_diagnosis)).toEqual(o.predictions);
    const reg = await (await new Ridge().train("area_mean", tutorial, { features: { include: ["radius_mean"] } })).model.predict(tutorial, [0, 1]);
    expect((await reg.toDataset()).rows().map((x) => x.predicted_area_mean)).toEqual(reg.predictions);
  });
});

describe("several models (C) and prediction runs (D)", () => {
  it("predictMany: one job per model, the same rows; equal to runModels; compareModels equals comparePredictions, with the standings", async () => {
    const models = await Promise.all(ALGS.map((a) => Model.load(path.join(fixtures, `${a}_model.json`))));
    const before = workerPool().stats.completed;
    const outs = await predictMany(models, parts.validation!);
    expect(workerPool().stats.completed - before).toBe(3);
    const ds = stateOf(parts.validation!).ds;
    const labels = ALGS.map((a) => `${a}_model.json (${a})`);
    const ref = await runModels(ex, { dataset: ds, models: models.map((m, i) => ({ file: fileToRun(TrainedModel.fileOf(m), "skip"), label: labels[i]! })) });
    outs.forEach((o, i) => expect(o.predictions).toEqual(ref[i]!.result!.predictions));
    const c = await compareModels(outs);
    const pairs = comparePredictions(ex, ds, models.map((m, i) => ({ label: labels[i]!, file: TrainedModel.fileOf(m), result: ref[i]!.result! })));
    expect(c.pairs).toEqual(JSON.parse(JSON.stringify(pairs)));
    expect(c.pairs.length).toBe(3);
    const acc = c.ranking!.metrics.find((m) => m.id === "accuracy")!;
    expect(acc.standings[0]!.place).toBe("1st");
    expect(acc.standings.map((s) => s.value)).toEqual([...outs.map((o) => o.metrics.values!.accuracy!.value)].sort((a, b) => b! - a!));
    expect(c.ranking!.metrics.some((m) => m.id === "outlier_share")).toBe(false);
    await expect(compareModels([outs[0]!])).rejects.toBeInstanceOf(OptionError);
    await expect(compareModels(JSON.parse(JSON.stringify(outs)) as ModelOutput[])).rejects.toThrow(/not copies/);
  });

  it("PredictionRun: the run file, written and read back", async () => {
    const models = await Promise.all(ALGS.slice(0, 2).map((a) => Model.load(path.join(fixtures, `${a}_model.json`))));
    const outs = await predictMany(models, parts.validation!);
    const run = await PredictionRun.of(outs);
    const f = await run.save(path.join(dir, "run"));
    const text = fs.readFileSync(f, "utf8");
    expect(readArtifact(text, ["prediction"]).items[0]!.format).toBe("spinoml-prediction-run");
    const ds = stateOf(parts.validation!).ds;
    const labels = ALGS.slice(0, 2).map((a) => `${a}_model.json (${a})`);
    const ref = await runModels(ex, { dataset: ds, models: models.map((m, i) => ({ file: fileToRun(TrainedModel.fileOf(m), "skip"), label: labels[i]! })) });
    const okDone = models.map((m, i) => ({ label: labels[i]!, file: TrainedModel.fileOf(m), result: ref[i]!.result! }));
    const expected = predictionRunFileCore({ name: parts.validation!.name, dataset: ds }, okDone, comparePredictions(ex, ds, okDone), run.createdAt);
    expect(JSON.parse(text)).toEqual(JSON.parse(JSON.stringify(expected)));
    const back = await PredictionRun.load(f);
    expect(back.dataset).toEqual({ name: "breast-cancer-dataset.csv — validation", fingerprint: parts.validation!.fingerprint });
    expect(back.outputs.map((o) => o.model)).toEqual(labels);
    expect(back.outputs[0]!.predictions).toEqual(outs[0]!.predictions);
    expect((await back.models()).map((m) => m.algorithmId)).toEqual(["logistic_regression", "random_forest_classifier"]);
    expect(back.comparison.length).toBe(1);
    await expect(PredictionRun.load(writeFile(dir, "nope.json", "{}"))).rejects.toThrow();
  });
});

// A row to predict with a missing cell. A model without
// an imputing step refuses it with the column named; a model whose script imputes gives the imputed row's
// prediction.
describe("a missing cell in the rows to predict", () => {
  const text = (rows: string[]) => `x1,x2,y\n${rows.join("\n")}\n`;
  const train = Array.from({ length: 40 }, (_, i) => `${(i * 0.7) % 9},${(i * 1.3) % 5},${((i * 0.7) % 9) * 2 - ((i * 1.3) % 5)}`);
  it("without an imputing step: refused, the column named", async () => {
    const d = await Dataset.fromText(text(train), { name: "t.csv" });
    const r = await new Ridge().train("y", d, { baselines: false });
    const holed = await Dataset.fromText(text(["1,,3", "2,1,3"]), { name: "h.csv" });
    await expect(r.model.predict(holed)).rejects.toThrow(/missing.*x2|x2.*missing/i);
  });

  it("with an imputing step in the script: the missing cell is imputed by the saved step", async () => {
    const d = await Dataset.fromText(text(train), { name: "t.csv" });
    const script = new DataScript().add("impute_simple", { columns: ["x2"], strategy: "mean" });
    const r = await new Ridge().train("y", d, { script, baselines: false, protocol: { kind: "none" } });
    const mean = train.map((l) => Number(l.split(",")[1])).reduce((a, b) => a + b, 0) / train.length;
    const holed = await Dataset.fromText(text(["1,,3", "2,1.5,3"]), { name: "h.csv" });
    const filled = await Dataset.fromText(text([`1,${mean},3`, "2,1.5,3"]), { name: "f.csv" });
    const a = await r.model.predict(holed, null, { dataState: "raw" });
    const b = await r.model.predict(filled, null, { dataState: "raw" });
    expect(a.predictions[0]).toBeCloseTo(b.predictions[0] as number, 12);
  });
});
