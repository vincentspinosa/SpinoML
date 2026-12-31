/**
 * A training read back from its files; a prediction run as a chart source.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { Data, Dataset, type SplitDatasets } from "../src/data/index";
import { Chart } from "../src/charts/index";
import { Model, PredictionRun, TrainingResult, predictMany } from "../src/models/index";
import { OptionError, UnsupportedFormatError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { tmpDir } from "./data-helpers";

const fixtures = path.join(repoRoot, "tests/fixtures/files");
const dir = tmpDir("files-sources");
const ALGS = ["logistic_regression", "random_forest_classifier", "mlp"] as const;
let parts: SplitDatasets;
const fn = (o: unknown) => JSON.stringify(o, (_k, v) => (typeof v === "function" ? `fn:${String(v)}` : v));

beforeAll(async () => {
  parts = (await Data.run(path.join(fixtures, "script.json"), await Dataset.tutorial())) as SplitDatasets;
});
afterAll(() => SpinoML.close());

describe("TrainingResult.fromFiles", () => {
  it("the reference training files read back equal the package's own training of the same configuration", async () => {
    for (const alg of ALGS) {
      const r = await new Model(alg).train(undefined, parts.train, { config: path.join(fixtures, `${alg}_training-config.json`) });
      const f = await TrainingResult.fromFiles({ metrics: path.join(fixtures, `${alg}_metrics.json`), outputs: path.join(fixtures, `${alg}_outputs.json`), model: path.join(fixtures, `${alg}_model.json`), data: parts.train });
      expect([f.algorithmId, f.task, f.target, f.labels], alg).toEqual([alg, r.task, r.target, r.labels]);
      expect(f.summary, alg).toEqual(r.summary);
      expect(f.baselineSummary, alg).toEqual(r.baselineSummary);
      expect(f.protocol, alg).toEqual(r.protocol);
      expect(f.splits!.map((s) => s.evals.map((e) => e.metrics)), alg).toEqual(r.splits.map((s) => s.evals.map((e) => e.metrics)));
      expect(f.warnings, alg).toEqual(TrainingResult.resultOf(r).warnings);
      expect(f.outputs!.map((o) => [o.name, o.rowIndexes, o.yTrue, o.predictions, o.proba]), alg).toEqual(r.outputs.map((o) => [o.name, o.rowIndexes, o.yTrue, o.predictions, o.proba]));
      expect(f.model!.toJSON().algorithmState, alg).toEqual(r.model.toJSON().algorithmState);
      expect([f.introspection, f.diagnostics, f.history]).toEqual([null, null, null]);
    }
  }, 300_000);

  it("any of the files alone; their contents written again; refusals", async () => {
    const m = await TrainingResult.fromFiles({ metrics: path.join(fixtures, "mlp_metrics.json") });
    expect([m.outputs, m.model, m.summary !== null]).toEqual([null, null, true]);
    const j = await m.saveMetrics(path.join(dir, "m.json"));
    expect(JSON.parse(fs.readFileSync(j, "utf8"))).toEqual(JSON.parse(fs.readFileSync(path.join(fixtures, "mlp_metrics.json"), "utf8")));
    expect(fs.readFileSync(await m.saveMetrics(path.join(dir, "m.csv")), "utf8")).toBe(fs.readFileSync(path.join(fixtures, "mlp_metrics.csv"), "utf8"));
    const o = await TrainingResult.fromFiles({ outputs: path.join(fixtures, "mlp_outputs.json") });
    expect(o.outputs![0]!.rowIndexes).toBeNull();
    expect(JSON.parse(fs.readFileSync(await o.saveOutputs(path.join(dir, "o")), "utf8"))).toEqual(JSON.parse(fs.readFileSync(path.join(fixtures, "mlp_outputs.json"), "utf8")));
    await expect(TrainingResult.fromFiles({})).rejects.toBeInstanceOf(OptionError);
    await expect(TrainingResult.fromFiles({ metrics: path.join(fixtures, "mlp_outputs.json") })).rejects.toBeInstanceOf(UnsupportedFormatError);
    await expect(TrainingResult.fromFiles({ metrics: path.join(fixtures, "mlp_metrics.json"), model: path.join(fixtures, "logistic_regression_model.json") })).rejects.toThrow(/different models/);
  });
});

describe("a prediction run as a chart source", () => {
  it("each model's outputs, with its model: the charts equal those drawn from predict's output", async () => {
    const models = await Promise.all(ALGS.map((a) => Model.load(path.join(fixtures, `${a}_model.json`))));
    const outs = await predictMany(models, parts.validation!);
    const file = await (await PredictionRun.of(outs)).save(path.join(dir, "run"));
    for (const [i, alg] of ALGS.entries()) {
      const label = `${alg}_model.json (${alg})`;
      for (const kind of ["confusion", "roc", "pr"]) {
        const a = await Chart.create(kind, { predictionRun: file, modelLabel: label });
        const b = await Chart.create(kind, { output: outs[i]! });
        expect(fn(a.option), `${kind} ${alg}`).toBe(fn(b.option));
      }
    }
    // The run's models are the fitted models (charts that read them).
    const run = await PredictionRun.load(file);
    expect((await Chart.create("coefficients", { predictionRun: run, modelLabel: "logistic_regression_model.json (logistic_regression)" })).kind).toBe("coefficients");
    expect((await Chart.create("confusion", { predictionRun: run })).document.kind).toBe("confusion");
    await expect(Chart.create("confusion", { predictionRun: run, modelLabel: "mlp" })).rejects.toThrow(/did you mean "mlp_model.json \(mlp\)"/);
    await expect(Chart.create("histogram", { predictionRun: run }, { columns: ["radius_mean"] })).rejects.toThrow(/not drawn from model outputs/);
  });
});
