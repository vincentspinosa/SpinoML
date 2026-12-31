/**
 * The package inside an application: data and models from memory, predictions served from rows,
 * what a model expects, long tasks, and results as JSON.
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { afterAll, describe, expect, it } from "vitest";
import { Chart } from "../src/charts/chart";
import { exportProfile, saveProfile } from "../src/data/profile";
import { Dataset } from "../src/data/dataset";
import type { Row } from "../src/data/rows";
import { DataScript, type SplitDatasets } from "../src/data/script";
import { CancelledError, ColumnTypeError, ModelFormatError, OptionError, SchemaMismatchError } from "../src/internal/errors";
import { IsolationForest, KMeans, LogisticRegression, MLP, RandomForestClassifier, Ridge } from "../src/models/classes.generated";
import { Model } from "../src/models/model";
import { compareModels, predictMany, PredictionRun } from "../src/models/predict";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { tmpDir } from "./data-helpers";
import { repoRoot } from "./helpers";

const dir = tmpDir("integration");
const fixtures = path.join(repoRoot, "tests/fixtures/files");
const tutorial = await Dataset.tutorial();
const read = (f: string) => fs.readFileSync(f);
const bytes = (s: string) => Buffer.from(s, "utf8");
afterAll(() => SpinoML.close());

/** A table with every kind of column, a script that needs them, and a model trained through it. */
const people: Row[] = Array.from({ length: 120 }, (_, i) => ({
  age: i % 11 === 0 ? null : 20 + ((i * 7) % 50),
  income: 1000 + ((i * 37) % 900) + 0.5,
  city: ["Paris", "Lyon", "Nice"][i % 3]!,
  zip: ["01000", "69000", "75001"][(i * 5) % 3]!,
  member: i % 4 === 0,
  churned: (i * 7) % 50 > 24 ? "yes, left" : "stayed",
}));
const types = { zip: "Categorical" } as const;
async function peopleModel() {
  const data = await Dataset.fromRows(people, { name: "people", types, target: "churned" });
  const script = new DataScript("prep").add("impute_simple", { columns: ["age"], strategy: "median" }).add("one_hot", { columns: ["city", "zip"] }).add("scale_standard", { columns: ["age", "income"] });
  return { data, script, result: await new RandomForestClassifier({ nEstimators: 10 }).train("churned", data, { script }) };
}

describe("data from memory", () => {
  it("fromRows reads rows as the same table in a CSV file", async () => {
    const rows = tutorial.rows() as Row[];
    const d = await Dataset.fromRows(rows, { name: "breast-cancer-dataset.csv" });
    expect(d.columns).toEqual(tutorial.columns);
    expect(d.rows()).toEqual(rows);
    expect(d.fingerprint).toBe(tutorial.fingerprint);
  });

  it("fromRows: missing values, types, roles, values with quotes and line breaks", async () => {
    const d = await Dataset.fromRows(
      [
        { a: 1, b: "NA", c: true, d: new Date("2024-03-04T05:06:07Z"), e: 'say "hi",\nok', big: 9007199254740993n },
        { a: null, b: "", c: false, d: null, e: " x ", big: 2 },
        { a: NaN, b: "007", c: undefined, e: "z", late: 0.1 },
      ],
      { types: { b: "Text" }, target: "a", roles: { e: "exclude" }, idColumn: "big" },
    );
    expect(d.columns.map((c) => [c.name, c.type, c.role, c.missing])).toEqual([["a", "Integer", "target", 2], ["b", "Text", "feature", 1], ["c", "Boolean", "feature", 1], ["d", "Datetime", "feature", 2], ["e", expect.stringMatching(/Text|Categorical/), "exclude", 0], ["big", "Integer", "id", 1], ["late", "Float", "feature", 2]]);
    expect(d.rows()[0]).toMatchObject({ a: 1, b: "NA", c: true, d: "2024-03-04T05:06:07Z", e: 'say "hi",\nok', big: "9007199254740993" });
    expect(d.rows()[1]!.e).toBe(" x ");
    expect(d.rows()[2]!.b).toBe("007");
    await expect(Dataset.fromRows([])).rejects.toThrow(/empty/);
    await expect(Dataset.fromRows([[1]] as never)).rejects.toThrow(/row 0 is not a plain object/);
    await expect(Dataset.fromRows([{ a: { b: 1 } }] as never)).rejects.toThrow(/row 0, column "a"/);
    await expect(Dataset.fromRows([{ a: Infinity }])).rejects.toBeInstanceOf(ColumnTypeError);
    await expect(Dataset.fromRows([{ a: 1 }], { type: {} } as never)).rejects.toThrow(/did you mean "types"/);
    await expect(Dataset.fromRows([{ a: "x" }], { types: { a: "Integer" } })).rejects.toBeInstanceOf(ColumnTypeError);
  });

  it("fromBuffer reads an upload as load reads the file, encoding included", async () => {
    const latin = Buffer.from("ville;n\nOrléans;1,5\nNîmes;2\n", "latin1");
    const f = path.join(dir, "latin.csv");
    fs.writeFileSync(f, latin);
    const [a, b] = [await Dataset.load(f), await Dataset.fromBuffer(latin, { name: "latin.csv" })];
    expect(b.rows()).toEqual(a.rows());
    expect(b.scan).toEqual(a.scan);
    expect(b.rows()[0]).toEqual({ ville: "Orléans", n: 1.5 });
    expect((await Dataset.fromBuffer(new Uint8Array(latin).buffer, { name: "latin.csv" })).fingerprint).toBe(a.fingerprint);
    await expect(Dataset.fromBuffer("a,b" as never)).rejects.toThrow(/bytes/);
  });
});

describe("models and files from memory", () => {
  it("Model.fromJSON: the object, the text and the bytes are the file", async () => {
    for (const name of ["logistic_regression_model.json", "random_forest_classifier_model.json", "mlp_model.json"]) {
      const file = path.join(fixtures, name);
      const loaded = await Model.load(file);
      const want = await loaded.predict(tutorial, { dataState: "raw" });
      const text = read(file).toString("utf8");
      for (const v of [JSON.parse(text), text, new Uint8Array(read(file)), loaded.toJSON()]) {
        const m = await Model.fromJSON(v);
        const o = await m.predict(tutorial, { dataState: "raw" });
        expect([o.predictions, o.proba], name).toEqual([want.predictions, want.proba]);
      }
      expect((await Model.fromJSON(text)).modelIdentity.modelFingerprint).toBe(loaded.modelIdentity.modelFingerprint);
    }
    const bad = (await Model.load(path.join(fixtures, "logistic_regression_model.json"))).toJSON() as { algorithmState: { state: { coef: number[] } } };
    bad.algorithmState.state.coef[0]! += 1;
    await expect(Model.fromJSON(bad)).rejects.toBeInstanceOf(ModelFormatError);
    await expect(Model.fromJSON("{")).rejects.toBeInstanceOf(ModelFormatError);
    await expect(Model.fromJSON(3)).rejects.toBeInstanceOf(OptionError);
  });

  it("each content method gives the bytes of the file its save method writes", async () => {
    const r = await new LogisticRegression().train("diagnosis", tutorial, { features: { include: ["radius_mean", "texture_mean"] } });
    const o = await r.model.predict(tutorial, [0, 1, 2]);
    const run = await PredictionRun.of([o]);
    const script = new DataScript("s").add("drop_columns", { columns: ["id"] });
    const chart = await Chart.create("scatter_trend", { dataset: tutorial }, { columns: ["radius_mean", "area_mean"] });
    const at = (n: string) => path.join(dir, n);
    const same: Array<[string, string | Uint8Array]> = [
      [await tutorial.toCsv(at("d.csv"), { separator: ";" }), tutorial.toCsvText({ separator: ";" })],
      [await saveProfile(tutorial, at("p.csv")), exportProfile(tutorial, "csv")],
      [await saveProfile(tutorial, at("p.json")), exportProfile(tutorial, "json")],
      [await r.saveOutputs(at("o.json")), r.toOutputsJson()],
      [await r.saveMetrics(at("m.json")), r.toMetricsJson()],
      [await r.saveMetrics(at("m.csv")), r.toMetricsCsv()],
      [await r.saveReport(at("r.html")), await r.toHtml()],
      [await r.saveReport(at("r.md")), await r.toMarkdown()],
      [await r.savePredictionsCsv(at("pr.csv")), r.toPredictionsCsv()],
      [await r.saveTrainingConfig(at("t.json")), JSON.stringify(r.toTrainingConfig(), null, 2)],
      [await o.saveCsv(at("oc.csv")), o.toCsvText()],
      [await o.saveOutputs(at("oo.json")), o.toOutputsJson()],
      [await run.save(at("run.json")), JSON.stringify(run, null, 2)],
      [await script.save(at("s.json")), JSON.stringify(script, null, 2)],
      [await new Ridge({ alpha: 3 }).saveConfig(at("cfg.json")), JSON.stringify(new Ridge({ alpha: 3 }).toConfig(), null, 2)],
    ];
    for (const f of ["svg", "csv", "json", "html", "png"] as const) same.push([await chart.save(at(`c.${f}`)), await chart.toBuffer(f)]);
    // Dates written in some files (the moment they are made) are not compared.
    const plain = (b: Uint8Array | string) => Buffer.from(b).toString("latin1").replace(/\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z/g, "T").replace(/zr\d+(-cls-\d+)?/g, "zr");
    for (const [f, content] of same) expect(plain(typeof content === "string" ? bytes(content) : content) === plain(read(f)), f).toBe(true);
    // And back.
    expect((await PredictionRun.fromJSON(run.toJSON())).outputs).toEqual(run.outputs);
    expect((await PredictionRun.fromJSON(read(at("run.json")))).toJSON()).toEqual(run.toJSON());
    expect((await DataScript.fromJSON(JSON.stringify(script))).toJSON()).toEqual(script.toJSON());
    expect((await new LogisticRegression().train("diagnosis", tutorial, { config: r.toTrainingConfig() })).summary).toEqual(r.summary);
    expect((await Model.fromConfig(new Ridge({ alpha: 3 }).toConfig())).params.alpha).toBe(3);
  });

  it("a training resumes from a checkpoint kept in memory", async () => {
    const options = { features: { include: ["radius_mean", "texture_mean"] }, protocol: { kind: "none" as const } };
    // Long enough for the pause to come before the end, on a slow machine too.
    const model = new MLP({ epochs: 6000, hiddenLayers: [8] });
    const whole = await model.train("diagnosis", tutorial, options);
    const run = model.train("diagnosis", tutorial, options);
    expect(run.checkpointJSON()).toBeNull();
    const info = await run.pause();
    const kept = JSON.stringify(run.checkpointJSON());
    await run.cancel();
    expect(info!.epoch).toBeGreaterThan(0);
    for (const v of [JSON.parse(kept), bytes(kept)]) expect((await model.train("diagnosis", tutorial, { ...options, resumeFrom: v })).model.toJSON().algorithmState).toEqual(whole.model.toJSON().algorithmState);
  });

  it("nothing in these paths touches the disk", () => {
    const script = `
      import fs from "node:fs"; import fsp from "node:fs/promises";
      const no = (n, old) => function (p, ...a) { if (/node_modules|[\\\\/]dist[\\\\/]/.test(String(p))) return old.call(this, p, ...a); throw new Error("the disk was used: " + n); };
      const m = await import(${JSON.stringify(pathToFileURL(path.join(repoRoot, "package/dist/index.js")).href)});
      for (const o of [fs, fsp, fs.promises]) for (const k of ["readFile", "writeFile", "open", "rename", "stat", "access", "mkdir", "rm", "unlink", "copyFile", "appendFile", "readFileSync", "writeFileSync", "openSync", "statSync", "existsSync", "mkdirSync", "renameSync", "createReadStream", "createWriteStream"]) if (o[k]) o[k] = no(k, o[k]);
      const d = await m.Dataset.fromRows(${JSON.stringify(people)}, { types: { zip: "Categorical" } });
      const s = new m.DataScript("p").add("impute_simple", { columns: ["age"] }).add("one_hot", { columns: ["city", "zip"] });
      const r = await new m.LogisticRegression().train("churned", d, { script: s });
      const model = await m.Model.fromJSON(JSON.stringify(r.model));
      const o = await model.predict(${JSON.stringify(people.slice(0, 3))});
      const c = await m.Chart.create("roc", { result: r });
      const texts = [d.toCsvText(), r.toMetricsCsv(), await r.toHtml(), o.toCsvText(), JSON.stringify(o), JSON.stringify(r), JSON.stringify(c), c.toSvg(), Buffer.from(await c.toBuffer("json")).toString()];
      console.log(JSON.stringify([o.predictions.length, texts.every((t) => t.length > 20)]));`;
    expect(JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" }).trim())).toEqual([3, true]);
  });
});

describe("predictions from rows", () => {
  it("one row, or many: the predictions of the same rows in a dataset, whatever the preprocessing", async () => {
    const { data, result } = await peopleModel();
    const want = await result.model.predict(data);
    const many = await result.model.predict(people);
    expect([many.predictions, many.proba]).toEqual([want.predictions, want.proba]);
    expect(many.metrics.values!.accuracy).toEqual(want.metrics.values!.accuracy);
    // Alone, a text such as "75001" is still the category it was in training; a boolean may be 0 or 1.
    for (const i of [0, 1, 2, 11, 40]) {
      const { churned: _c, ...row } = people[i]!;
      const one = await result.model.predict({ ...row, member: row.member ? 1 : 0, zip: row.zip === "75001" ? 75001 : row.zip, other: "ignored" });
      expect([one.predictions, one.proba]).toEqual([[want.predictions[i]], [want.proba![i]]]);
      expect(one.metrics.status).toBe("no_ground_truth");
    }
    // Without preprocessing: every family.
    const rows = tutorial.rows().slice(0, 40) as Row[];
    const features = { include: ["radius_mean", "texture_mean", "area_mean"] };
    for (const m of [new Ridge(), new KMeans({ nClusters: 3 }), new IsolationForest()]) {
      const r = await m.train(m instanceof Ridge ? "smoothness_mean" : null, tutorial, { features });
      const [a, b] = [await r.model.predict(tutorial, { start: 0, stop: 40 }), await r.model.predict(rows)];
      expect([b.predictions, b.scores], m.label).toEqual([a.predictions, a.scores]);
    }
  });

  it("skipping the checks changes no prediction", async () => {
    const { result, data } = await peopleModel();
    const full = await result.model.predict(people);
    const quick = await result.model.predict(people, { extrapolation: false, metrics: false });
    expect([quick.predictions, quick.proba, quick.rowIndexes]).toEqual([full.predictions, full.proba, full.rowIndexes]);
    expect(quick.extrapolation).toBeNull();
    expect(quick.metrics).toMatchObject({ status: "skipped", values: null });
    const [a, b] = await predictMany([result.model, result.model], people.slice(0, 5));
    expect(a!.predictions).toEqual(b!.predictions);
    expect((await result.model.predict(data, null, { metrics: false })).metrics.status).toBe("skipped");
  });

  it("a model whose script removes a column, trained without a target role: rows without the identifier and the target", async () => {
    const script = new DataScript("s").add("drop_columns", { columns: ["id"] }).add("scale_minmax", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
    const r = await new LogisticRegression().train("diagnosis", (await script.run(tutorial)) as Dataset);
    const want = await r.model.predict(tutorial);
    const rows = tutorial.rows() as Row[];
    expect((await r.model.predict(rows)).proba).toEqual(want.proba);
    const bare = rows.map(({ id: _i, diagnosis: _d, ...x }) => x);
    const got = await r.model.predict(bare);
    expect([got.predictions, got.proba, got.metrics.status]).toEqual([want.predictions, want.proba, "no_ground_truth"]);
    const names = (await r.model.inputSchema()).columns.map((c) => c.name);
    expect(names).toEqual(Object.keys(bare[0]!)); // "id" is removed by the script: not asked for
    // A file without the target too.
    const file = await Dataset.fromText(tutorial.toCsvText().split("\n").map((l) => l.split(",").filter((_, i) => i !== 1).join(",")).join("\n"));
    expect((await r.model.predict(file)).proba).toEqual(want.proba);
  });

  it("clear errors", async () => {
    const { result, data } = await peopleModel();
    const m = result.model;
    const row = people[1]!;
    await expect(m.predict({ ...row, age: "42" })).rejects.toThrow(/row 0, "age" must be a number \(got "42"\)/);
    await expect(m.predict([row, { ...row, member: "maybe" }])).rejects.toThrow(/row 1, "member" must be true or false/);
    await expect(m.predict([])).rejects.toThrow(/empty/);
    await expect(m.predict([1] as never)).rejects.toThrow(/row 0 is not a plain object/);
    expect((await m.predict([people[0]!, row], [1])).rowIndexes).toEqual([1]);
    await expect(m.predict([row], [1])).rejects.toThrow(/outside the dataset/);
    await expect(m.predict(data, { extrapolation: false } as never, {})).rejects.toThrow(/second argument is the row selection/);
    await expect(m.predict([row], { metric: false } as never)).rejects.toThrow(/did you mean "metrics"/);
    await expect(m.predict([row], { metrics: "no" } as never)).rejects.toThrow(/"metrics" is true or false/);
    await expect(m.predict({ ...row, income: null })).rejects.toThrow(/row 0 has no value for “income”/);
    // A model without a preparation reads its features as they are.
    const plain = await new Ridge().train("area_mean", tutorial, { features: { include: ["radius_mean"] } });
    await expect(plain.model.predict(data)).rejects.toThrow(/holds no preprocessing.*radius_mean.*prepares the new rows itself/);
    await expect(plain.model.predict(data)).rejects.toBeInstanceOf(SchemaMismatchError);
  });

  it("the model travels to each worker once; warmUp sends it everywhere; a freed model leaves the workers", async () => {
    SpinoML.configure({ workers: 2 });
    const m = await Model.load(path.join(fixtures, "random_forest_classifier_model.json"));
    await m.warmUp();
    const pool = workerPool();
    expect(pool.stats.modelsSent).toBe(2);
    await Promise.all(Array.from({ length: 40 }, (_, i) => m.predict(tutorial, [i], { dataState: "raw" })));
    expect(pool.stats.modelsSent).toBe(2);
    expect(pool.stats.datasetsSent).toBeLessThanOrEqual(2);
    // Many models: a worker keeps the last ones, and an earlier one is sent again when it is needed.
    const text = JSON.stringify(m);
    const copies = await Promise.all(Array.from({ length: 12 }, () => Model.fromJSON(text)));
    const want = (await m.predict(tutorial, [0, 300], { dataState: "raw" })).proba;
    for (const c of [...copies, ...copies]) expect((await c.predict(tutorial, [0, 300], { dataState: "raw" })).proba).toEqual(want);
    SpinoML.configure({ workers: null as never });
  });

  it("memory stays stable over thousands of predictions", () => {
    const script = `
      const m = await import(${JSON.stringify(pathToFileURL(path.join(repoRoot, "package/dist/index.js")).href)});
      m.SpinoML.configure({ workers: 2 });
      const model = await m.Model.load(${JSON.stringify(path.join(fixtures, "random_forest_classifier_model.json"))});
      const rows = (await m.Dataset.tutorial()).rows();
      const { columns } = await model.inputSchema();
      const round = async () => { for (let i = 0; i < 10000; i += 50) await Promise.all(Array.from({ length: 50 }, (_, k) => model.predict(rows[(i + k) % rows.length], { dataState: "raw", metrics: false }))); globalThis.gc(); const u = process.memoryUsage(); return { all: u.rss / 1048576, objects: u.heapUsed / 1048576 }; };
      // Node.js takes memory by steps: some rounds of 10,000 predictions take a lot, the others nothing. A leak takes some at each round.
      const rounds = [await round()];
      const quiet = (i) => i > 0 && rounds[i].all - rounds[i - 1].all < 3;
      do rounds.push(await round()); while (rounds.length < 11 && !(quiet(rounds.length - 1) && quiet(rounds.length - 2)));
      await m.SpinoML.close();
      console.log(JSON.stringify(rounds));`;
    const rounds = JSON.parse(execFileSync(process.execPath, ["--expose-gc", "--input-type=module", "-e", script], { encoding: "utf8" }).trim()) as Array<{ all: number; objects: number }>;
    console.log(`memory after each round of 10,000 predictions: ${rounds.map((r) => r.all.toFixed(0)).join(", ")} MB`);
    const taken = rounds.slice(1).map((r, i) => r.all - rounds[i]!.all);
    expect(taken.slice(-2).filter((mb) => mb >= 3), "MB taken by each of the last two rounds").toEqual([]);
    expect(rounds.at(-1)!.objects).toBeLessThan(rounds[0]!.objects + 5);
  }, 400_000);
});

describe("what a model expects", () => {
  it("inputSchema: the columns before the preprocessing", async () => {
    const { result } = await peopleModel();
    const s = await result.model.inputSchema();
    expect(s).toMatchObject({ formatVersion: "1.0.0", algorithmId: "random_forest_classifier", task: "binary", target: "churned" });
    expect(s.columns).toEqual([
      { name: "age", type: "Integer", nullable: true, categories: null, min: null, max: null },
      { name: "income", type: "Float", nullable: false, categories: null, min: null, max: null },
      { name: "city", type: "Categorical", nullable: expect.any(Boolean), categories: ["Paris", "Lyon", "Nice"], min: null, max: null },
      { name: "zip", type: "Categorical", nullable: expect.any(Boolean), categories: expect.arrayContaining(["01000", "69000", "75001"]), min: null, max: null },
      { name: "member", type: "Boolean", nullable: false, categories: null, min: 0, max: 1 },
    ]);
    // What it says of missing values is what a prediction does.
    for (const c of s.columns) {
      const p = result.model.predict({ ...people[1]!, [c.name]: null });
      if (c.nullable) expect((await p).predictions.length, c.name).toBe(1);
      else await expect(p, c.name).rejects.toThrow();
    }
    const j = await result.model.toJsonSchema();
    expect(j).toMatchObject({ $schema: "https://json-schema.org/draft/2020-12/schema", type: "object", additionalProperties: true, properties: { age: { type: ["number", "null"] }, member: { type: "boolean" } } });
    expect(j.required).toEqual(s.columns.filter((c) => !c.nullable).map((c) => c.name));
    // Without preprocessing: the features, with the training rows' ranges.
    const r = await new Ridge().train("area_mean", tutorial, { features: { include: ["radius_mean"] }, protocol: { kind: "none" } });
    const radius = tutorial.rows().map((x) => Number(x.radius_mean));
    expect((await r.model.inputSchema()).columns).toEqual([{ name: "radius_mean", type: "Float", nullable: false, categories: null, min: Math.min(...radius), max: Math.max(...radius) }]);
    // The reference files.
    for (const f of ["logistic_regression_model.json", "mlp_model.json"]) expect((await (await Model.load(path.join(fixtures, f))).inputSchema()).columns.length).toBeGreaterThan(20);
  });
});

describe("long tasks", () => {
  const features = { include: ["radius_mean", "texture_mean"] };
  it("signal stops train, search, predict, script runs and charts", async () => {
    const aborted = AbortSignal.abort();
    const model = await new LogisticRegression().train("diagnosis", tutorial, { features });
    const script = new DataScript("s").add("scale_standard", { columns: ["radius_mean"] });
    await expect(new Ridge().train("area_mean", tutorial, { features, signal: aborted })).rejects.toBeInstanceOf(CancelledError);
    await expect(new Ridge().search("area_mean", tutorial, { features, spaces: { alpha: [1, 2] }, signal: aborted })).rejects.toBeInstanceOf(CancelledError);
    await expect(model.model.predict(tutorial, { signal: aborted })).rejects.toBeInstanceOf(CancelledError);
    await expect(script.run(tutorial, null, { signal: aborted })).rejects.toBeInstanceOf(CancelledError);
    await expect(Chart.create("roc", { result: model }, { signal: aborted })).rejects.toBeInstanceOf(CancelledError);
    await expect(new Ridge().train("area_mean", tutorial, { signal: 1 } as never)).rejects.toThrow(/AbortSignal/);
    // While it runs.
    const stop = new AbortController();
    const run = new MLP({ epochs: 100000 }).train("diagnosis", tutorial, { features, signal: stop.signal });
    run.on("progress", () => stop.abort());
    await expect(run).rejects.toBeInstanceOf(CancelledError);
    expect(run.state).toBe("cancelled");
  });

  it("for await gives the progress until the end, then the result; a failure is thrown", async () => {
    const run = new MLP({ epochs: 20, hiddenLayers: [4] }).train("diagnosis", tutorial, { features, protocol: { kind: "none" } });
    const seen: number[] = [];
    for await (const p of run) seen.push(p.done);
    expect(seen.length).toBeGreaterThan(1);
    expect(run.state).toBe("completed");
    expect((await run).task).toBe("binary");
    for await (const _p of run) throw new Error("a finished run has no more progress");
    const bad = new Ridge().train("nope", tutorial);
    await expect((async () => { for await (const _p of bad); })()).rejects.toThrow(/nope/);
  });
});

describe("results as JSON", () => {
  it("result, predictions, comparison, profile and chart: plain JSON with a format version", async () => {
    const features = { include: ["radius_mean", "texture_mean"] };
    const r = await new LogisticRegression().train("diagnosis", tutorial, { features });
    const o = await r.model.predict(tutorial, [0, 1]);
    const k = await new KMeans({ nClusters: 2 }).train(null, tutorial, { features });
    const two = await predictMany([r.model, r.model], tutorial);
    const chart = await Chart.create("roc", { result: r });
    const values: unknown[] = [r.toJSON(), k.toJSON(), o.toJSON(), await compareModels(two), tutorial.profile, chart.toJSON()];
    for (const v of values) {
      expect((v as { formatVersion: string }).formatVersion).toBe("1.0.0");
      expect(JSON.parse(JSON.stringify(v))).toEqual(v);
    }
    expect(r.toJSON()).toMatchObject({ algorithmId: "logistic_regression", summary: r.summary, outputs: r.outputs, features: r.features });
    expect("model" in r.toJSON()).toBe(false);
    expect(o.toJSON().predictions).toEqual(o.predictions);
    expect(chart.toJSON()).toMatchObject({ kind: "roc", option: { series: expect.any(Array) } });
    const parts = (await new DataScript("s").add("split_train_test", {}).run(tutorial).catch(() => null)) as SplitDatasets | null;
    if (parts) expect(parts.train!.nRows + parts.test!.nRows).toBe(tutorial.nRows);
  });
});

describe("found while writing the tutorials", () => {
  it("only the selected rows are computed: a hole elsewhere is no problem, and the results are the same", async () => {
    const rows = Array.from({ length: 30 }, (_, i) => ({ a: i % 7, b: (i * 5) % 11, y: i + (i % 3) }));
    const { model } = await new Ridge().train("y", await Dataset.fromRows(rows), { protocol: { kind: "none" } });
    const holed = await Dataset.fromRows([{ a: null, b: 1 }, ...rows.map(({ a, b }) => ({ a, b }))]);
    await expect(model.predict(holed)).rejects.toThrow(/row 0 has no value for “a”/);
    const some = await model.predict(holed, [5, 2, -1]);
    expect(some.rowIndexes).toEqual([5, 2, 30]);
    const all = await model.predict(rows.map(({ a, b }) => ({ a, b })));
    expect(some.predictions).toEqual([all.predictions[4], all.predictions[1], all.predictions[29]]);
    await expect(model.predict(holed, [3, 0])).rejects.toThrow(/row 0 has no value for “a”/);
  });

  it("without a target, every row is used, and the clusters and outliers are measured", async () => {
    const data = await Dataset.fromRows(Array.from({ length: 40 }, (_, i) => ({ a: (i % 2) * 10 + (i % 5) / 10, b: (i % 2) * 10 + (i % 7) / 10 })));
    const k = await new KMeans({ nClusters: 2 }).train(null, data);
    expect(k.nTrainRows).toBe(40);
    expect(Object.keys(k.summary.train!)).toEqual(["silhouette", "davies_bouldin"]);
    expect((k.summary.train!.silhouette as { mean: number }).mean).toBeGreaterThan(0.9);
    const f = await new IsolationForest({ contamination: 0.1 }).train(null, data);
    expect((f.summary.train!.outlier_share as { mean: number }).mean).toBeCloseTo(0.1, 5);
  });

  it("an early-stopped network reports only the epochs it ran", async () => {
    const seen: Array<{ epoch: number; loss: number }> = [];
    const run = new MLP({ hiddenLayers: [8], epochs: 200, earlyStopping: true, patience: 3 }).train("diagnosis", tutorial, { features: { include: ["radius_mean", "texture_mean"] } });
    run.on("epoch", (e: { epoch: number; loss: number }) => seen.push(e));
    const r = await run;
    expect(seen.every((e) => e.loss > 0)).toBe(true);
    expect(seen.at(-1)!.epoch).toBe(r.history!.loss.length);
  });

  it("a validation dataset with other types is refused with the column's name", async () => {
    const a = await Dataset.fromRows([1, 2, 3, 4, 5, 6].map((x) => ({ x, y: x * 2.5 })));
    const b = await Dataset.fromRows([{ x: "one", y: 1.5 }, { x: "two", y: 2.5 }]);
    await expect(new Ridge().train("y", a, { validationData: b })).rejects.toThrow(SchemaMismatchError);
    await expect(new Ridge().train("y", a, { validationData: b })).rejects.toThrow(/“x” is Integer in the training dataset and (Categorical|Text) in the validation dataset/);
  });
});
