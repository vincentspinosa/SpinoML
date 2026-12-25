/**
 * Step 16 C T5: No-Code's ZIP downloads, read by the SDK. Both kinds: several files downloaded
 * "as one ZIP" (`downloadFiles`: the files side by side), and an element's ZIP (`writeArchive`:
 * the element, its contents and what it references). The files inside are the website's own
 * exports (tests/fixtures/sdk/, written by tests/e2e/sdk-export.spec.ts), and three ZIPs are real
 * downloads of the website (tests/fixtures/sdk/website-zips/).
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { zipStore } from "../../../src/project/zip";
import { writeArchive, type ArchiveElement } from "../../../src/archive/archive";
import { Data, Dataset, DataScript, fixData, type SplitDatasets } from "../src/data/index";
import { Chart } from "../src/charts/index";
import { Model, TrainedModel, TrainingResult } from "../src/models/index";
import { OptionError, UnsupportedFormatError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { tmpDir } from "./data-helpers";

const fixtures = path.join(repoRoot, "tests/fixtures/sdk");
const dir = tmpDir("zip-files");
const fx = (f: string) => path.join(fixtures, f);
const bytesOf = (f: string) => new Uint8Array(fs.readFileSync(fx(f)));
const writeZip = (name: string, files: string[]) => {
  const p = path.join(dir, name);
  fs.writeFileSync(p, zipStore(files.map((f) => ({ path: f, data: bytesOf(f) }))));
  return p;
};
const element = (uid: string, type: ArchiveElement["type"], name: string, slots: Record<string, unknown>, refs?: Record<string, string[]>): ArchiveElement => ({
  uid,
  type,
  title: name,
  name,
  createdAt: `2026-12-25T00:00:0${uid.length}.000Z`,
  facts: [],
  source: { page: "test", datasetName: null, datasetFingerprint: null },
  how: "auto",
  slots,
  ...(refs ? { refs } : {}),
});

afterAll(() => SpinoML.close());

describe("several files downloaded as one ZIP", () => {
  const zip = writeZip("training.zip", ["script.json", "logistic_regression_model.json", "logistic_regression_outputs.json", "logistic_regression_metrics.json", "logistic_regression_training-config.json", "breast-cancer-dataset_train.csv", "breast-cancer-dataset_validation.csv"]);

  it("each reader takes the one file of its kind, exactly as the file itself", async () => {
    expect((await DataScript.load(zip)).toObject()).toEqual((await DataScript.load(fx("script.json"))).toObject());
    const from_zip = await Model.load(zip);
    const from_file = await Model.load(fx("logistic_regression_model.json"));
    expect(from_zip.model_identity.model_fingerprint).toBe(from_file.model_identity.model_fingerprint);
    expect(from_zip.toJSON()).toEqual(from_file.toJSON());
    const training_files = await TrainingResult.fromFiles({ metrics: zip, outputs: zip, model: zip });
    const training_json = await TrainingResult.fromFiles({ metrics: fx("logistic_regression_metrics.json"), outputs: fx("logistic_regression_outputs.json"), model: fx("logistic_regression_model.json") });
    expect(training_files.summary).toEqual(training_json.summary);
    expect(training_files.outputs).toEqual(training_json.outputs);
  });

  it("Dataset.loadZip reads every table, as Dataset.load reads each file", async () => {
    const datasets = await Dataset.loadZip(zip);
    expect(datasets.map((d) => d.name)).toEqual(["breast-cancer-dataset_train.csv", "breast-cancer-dataset_validation.csv"]);
    for (const d of datasets) expect(d.fingerprint).toBe((await Dataset.load(fx(d.name))).fingerprint);
    await expect(Dataset.loadZip(writeZip("no-table.zip", ["script.json"]))).rejects.toThrow(UnsupportedFormatError);
  });

  it("Data.run takes the script from the ZIP; a training takes its configuration from it", async () => {
    const tutorial = await Dataset.tutorial();
    const from_zip = (await Data.run(zip, tutorial)) as SplitDatasets;
    const from_file = (await Data.run(fx("script.json"), tutorial)) as SplitDatasets;
    expect(from_zip.train.fingerprint).toBe(from_file.train.fingerprint);
    const result = await new Model("logistic_regression").train(undefined, from_zip.train, { config: zip });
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

describe("an element's ZIP (the element, its contents, what it references)", () => {
  it("a trained model and its script: each one read from its element, as No-Code would download it", async () => {
    const trained = await Model.load(fx("random_forest_classifier_model.json"));
    const script_object = JSON.parse(fs.readFileSync(fx("script.json"), "utf8")) as Record<string, unknown>;
    const archive = path.join(dir, "element.zip");
    fs.writeFileSync(archive, writeArchive([element("s1", "script", "Tutorial script", { script: script_object }), element("t1", "training", "Random forest", { model: TrainedModel.fileOf(trained) }, { script: ["s1"] })], { contents: ["element"] }));
    const from_zip = await Model.load(archive);
    expect(from_zip.toJSON()).toEqual(trained.toJSON());
    expect(from_zip.model_identity.model_fingerprint).toBe(trained.model_identity.model_fingerprint);
    expect((await DataScript.load(archive)).toObject()).toEqual(DataScript.fromObject(script_object).toObject());
    const rows = (await Data.run(archive, await Dataset.tutorial())) as SplitDatasets;
    const predictions_zip = await from_zip.predict(rows.validation!);
    const predictions_file = await trained.predict(rows.validation!);
    expect(predictions_zip.predictions).toEqual(predictions_file.predictions);
  });

  it("a ZIP that is not SpinoML's", async () => {
    const other = path.join(dir, "other.zip");
    fs.writeFileSync(other, zipStore([{ path: "notes.md", data: new TextEncoder().encode("# notes") }]));
    await expect(Model.load(other)).rejects.toThrow(UnsupportedFormatError);
  });
});

describe("ZIPs downloaded from the website", () => {
  const web = (f: string) => path.join(fixtures, "website-zips", f);

  it("Preprocessing's datasets as one ZIP: Dataset.loadZip reads the three tables", async () => {
    const datasets = await Dataset.loadZip(web("website_datasets.zip"));
    expect(datasets.length).toBe(3);
    expect(datasets.map((d) => d.name.replace(/_\d{8}-\d{4}/, ""))).toEqual(["line_train.csv", "line_test.csv", "line_step2_scale_standard.csv"]);
    for (const d of datasets) expect(d.needs_fixing).toBeNull();
  });

  it("Fix Dataset's saved script (an element's ZIP): fixData replays it on the same file", async () => {
    const fix_report = await fixData(web("shops.csv"), null, { steps: web("website_fix_script.zip") });
    expect(fix_report.dataset.n_rows).toBe(3);
    expect(fix_report.dataset.needs_fixing).toBeNull();
    expect(fix_report.steps_applied.length).toBeGreaterThan(0);
  });

  it("Visualize Data's charts as one ZIP: two charts, so Chart.load asks for one", async () => {
    const err = await Chart.load(web("website_charts.zip"), { dataset: await Dataset.tutorial() }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(OptionError);
    expect(String((err as Error).message)).toContain('"01_histogram.png", "02_residuals_vs_fitted.png"');
  });
});
