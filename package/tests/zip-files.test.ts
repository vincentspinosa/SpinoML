/** SpinoML files read from a ZIP: the files side by side, one file taken by its kind. */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { zipStore } from "../../tests/helpers/zip";
import { Data, Dataset, DataScript, type SplitDatasets } from "../src/data/index";
import { Chart } from "../src/charts/index";
import { Model, TrainingResult } from "../src/models/index";
import { OptionError, UnsupportedFormatError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { tmpDir } from "./data-helpers";

const fixtures = path.join(repoRoot, "tests/fixtures/files");
const dir = tmpDir("zip-files");
const fx = (f: string) => path.join(fixtures, f);
const bytesOf = (f: string) => new Uint8Array(fs.readFileSync(fx(f)));
const writeZip = (name: string, files: string[]) => {
  const p = path.join(dir, name);
  fs.writeFileSync(p, zipStore(files.map((f) => ({ path: f, data: bytesOf(f) }))));
  return p;
};
afterAll(() => SpinoML.close());

describe("several files in one ZIP", () => {
  const zip = writeZip("training.zip", ["script.json", "logistic_regression_model.json", "logistic_regression_outputs.json", "logistic_regression_metrics.json", "logistic_regression_training-config.json", "breast-cancer-dataset_train.csv", "breast-cancer-dataset_validation.csv"]);

  it("each reader takes the one file of its kind, exactly as the file itself", async () => {
    expect((await DataScript.load(zip)).toJSON()).toEqual((await DataScript.load(fx("script.json"))).toJSON());
    const fromZip = await Model.load(zip);
    const fromFile = await Model.load(fx("logistic_regression_model.json"));
    expect(fromZip.modelIdentity.modelFingerprint).toBe(fromFile.modelIdentity.modelFingerprint);
    expect(fromZip.toJSON()).toEqual(fromFile.toJSON());
    const trainingFiles = await TrainingResult.fromFiles({ metrics: zip, outputs: zip, model: zip });
    const trainingJson = await TrainingResult.fromFiles({ metrics: fx("logistic_regression_metrics.json"), outputs: fx("logistic_regression_outputs.json"), model: fx("logistic_regression_model.json") });
    expect(trainingFiles.summary).toEqual(trainingJson.summary);
    expect(trainingFiles.outputs).toEqual(trainingJson.outputs);
  });

  it("Dataset.loadZip reads every table, as Dataset.load reads each file", async () => {
    const datasets = await Dataset.loadZip(zip);
    expect(datasets.map((d) => d.name)).toEqual(["breast-cancer-dataset_train.csv", "breast-cancer-dataset_validation.csv"]);
    for (const d of datasets) expect(d.fingerprint).toBe((await Dataset.load(fx(d.name))).fingerprint);
    await expect(Dataset.loadZip(writeZip("no-table.zip", ["script.json"]))).rejects.toThrow(UnsupportedFormatError);
  });

  it("Data.run takes the script from the ZIP; a training takes its configuration from it", async () => {
    const tutorial = await Dataset.tutorial();
    const fromZip = (await Data.run(zip, tutorial)) as SplitDatasets;
    const fromFile = (await Data.run(fx("script.json"), tutorial)) as SplitDatasets;
    expect(fromZip.train.fingerprint).toBe(fromFile.train.fingerprint);
    const result = await new Model("logistic_regression").train(undefined, fromZip.train, { config: zip });
    expect(result.target).toBe("diagnosis");
  });

  it("no file of the kind, or several: a clear error naming what the ZIP holds", async () => {
    await expect(Model.fromConfig(zip)).rejects.toThrow(/training\.zip holds no .+ \(it holds: .*csv/);
    await expect(Model.fromConfig(zip)).rejects.toThrow(UnsupportedFormatError);
    const two = writeZip("two-models.zip", ["logistic_regression_model.json", "mlp_model.json"]);
    const err = await Model.load(two).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OptionError);
    expect(String((err as Error).message)).toContain('"logistic_regression_model.json", "mlp_model.json"');
  });
});

describe("other ZIPs", () => {
  it("a ZIP that is not SpinoML's", async () => {
    const other = path.join(dir, "other.zip");
    fs.writeFileSync(other, zipStore([{ path: "notes.md", data: new TextEncoder().encode("# notes") }]));
    await expect(Model.load(other)).rejects.toThrow(UnsupportedFormatError);
  });

  it("three tables: Dataset.loadZip reads each one", async () => {
    const datasets = await Dataset.loadZip(fx("zips/datasets.zip"));
    expect(datasets.map((d) => d.name)).toEqual(["line_train.csv", "line_test.csv", "line_step2_scale_standard.csv"]);
    for (const d of datasets) expect(d.needsFixing).toBeNull();
  });

  it("two charts: Chart.load asks for one", async () => {
    const err = await Chart.load(fx("zips/charts.zip"), { dataset: await Dataset.tutorial() }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OptionError);
    expect(String((err as Error).message)).toContain('"01_histogram.png", "02_residuals_vs_fitted.png"');
  });
});
