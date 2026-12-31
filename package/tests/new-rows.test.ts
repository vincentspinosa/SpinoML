/**
 * A small real project (the Titanic passengers, in its shape): types chosen by the user, a text cut by
 * a regular expression, categories, then new rows as an application receives them.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { Dataset, DataScript, describeOperation } from "../src/data/index";
import * as pre from "../src/preprocessing/index";
import { LogisticRegression, Model, Ridge, type TrainedModel } from "../src/models/index";
import { PreprocessingStateError, SchemaMismatchError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir, writeFile } from "./data-helpers";

const dir = tmpDir("new-rows");
const passengers = Array.from({ length: 90 }, (_, i) => `${i + 1},${i % 3 === 0 || i % 7 === 0 ? 1 : 0},${(i % 3) + 1},"Name${i}, ${["Mr", "Miss", "Mrs"][i % 3]}. X",${i % 5 ? 20 + (i % 40) : ""}`);
const text = `PassengerId,Survived,Class,Name,Age\n${passengers.join("\n")}\n`;
const row = { Class: 1, Name: "Dupont, Miss. Rose", Age: 30 };
let model: TrainedModel;
let file: string;

beforeAll(async () => {
  file = writeFile(dir, "passengers.csv", text);
  const d = await Dataset.load(file, { columns: [{ name: "Class", type: "Categorical" }] });
  const script = new DataScript("p").add("text_extract", { columns: ["Name"], pattern: ", ([^.]+)\\." }).add("drop_columns", { columns: ["PassengerId", "Name"] }).add("impute_simple", { columns: ["Age"] }).add("one_hot", { columns: ["Class", "Name_extract"] });
  model = (await new LogisticRegression().train("Survived", d, { script })).model;
});
afterAll(() => SpinoML.close());

describe("new rows, as an application receives them", () => {
  it("a file is read with the types of the training; a dataset with other types says how to read it", async () => {
    const out = await model.predict(file);
    expect([out.predictions.length, out.metrics.status]).toEqual([90, "computed"]);
    const one = await model.predict([{ Class: 1, Name: "Name0, Mr. X", Age: null }]);
    expect(one.proba![0]).toEqual(out.proba![0]);
    await expect(Dataset.load(file).then((d) => model.predict(d))).rejects.toThrow(/Dataset\.load\(file, \{ columns: \[\{"name":"Class","type":"Categorical"\}\] \}\)/);
  });

  it("a category never seen, or a missing one: the data's error, with what is known and what to do", async () => {
    for (const [bad, message] of [
      [{ ...row, Class: 4 }, /"Class" has categories unseen in training: 4\. Those of the training: 1, 2, 3\..*handleUnknown/],
      [{ ...row, Class: null }, /"Class" has a missing value, and none was missing in training/],
      [{ ...row, Name: "Rose" }, /"Name_extract" has a missing value/],
    ] as const) {
      const e = await model.predict(bad as never).then(() => null, (x: unknown) => x as Error);
      expect(e).toBeInstanceOf(PreprocessingStateError);
      expect(e!.message).toMatch(message);
    }
    await expect(model.predict({ ...row, Age: "old" })).rejects.toBeInstanceOf(SchemaMismatchError);
  });

  it("the schema says it before the prediction: what is required, and that a class can be a number", async () => {
    const s = (await model.toJsonSchema()) as { required: string[]; properties: Record<string, { type: unknown }> };
    expect(s.required).toEqual(["Class", "Name"]);
    expect([s.properties.Class!.type, s.properties.Age!.type, s.properties.Name!.type]).toEqual([["string", "number"], ["number", "null"], "string"]);
  });

  it("a training that meets a new category in a part: the same error", async () => {
    const d = await Dataset.fromRows(Array.from({ length: 40 }, (_, i) => ({ y: i % 2, c: i === 7 ? "rare" : "ab"[i % 2]!, x: i })), { types: { c: "Categorical" } });
    const script = new DataScript("s").add("one_hot", { columns: ["c"] });
    const e = await new LogisticRegression().train("y", d, { script, protocol: { kind: "kfold", nFolds: 5 } }).then(() => null, (x: unknown) => x as Error);
    expect(e).toBeInstanceOf(PreprocessingStateError);
    expect(e!.message).toMatch(/rare_group/);
  });
});

describe("names", () => {
  it("PassengerId and customerID are identifiers; paid and grid are not", async () => {
    const d = await Dataset.fromText("PassengerId,customerID,HasPaid,Grid\n1,1,5,7\n2,2,6,8\n");
    expect(d.columns.map((c) => c.role)).toEqual(["id", "id", "feature", "feature"]);
  });

  it("an operation says the names of the columns it makes, and they are those", async () => {
    const d = await Dataset.fromRows(Array.from({ length: 12 }, (_, i) => ({ city: ["Paris", "Lyon"][i % 2]!, name: `n${i}`, price: i, age: i % 4 ? i : null, start: `2024-01-${10 + i}`, end: `2024-02-${10 + i}`, month: i + 1 })));
    const made = async (f: Promise<Dataset>) => (await f).columns.map((c) => c.name).filter((n) => !d.columns.some((c) => c.name === n));
    const cases: Array<[string, Promise<Dataset>]> = [
      ["one_hot", pre.oneHot(d, { columns: ["city"] })], ["text_length", pre.textLength(d, { columns: ["name"] })], ["text_extract", pre.textExtract(d, { columns: ["name"] })],
      ["cyclical_encode", pre.cyclicalEncode(d, { columns: ["month"] })], ["missing_indicator", pre.missingIndicator(d, { columns: ["age"] })], ["outliers", pre.outliers(d, { columns: ["price"], action: "flag" })],
      ["group_stats", pre.groupStats(d, { columns: ["price"], groupBy: "city" })], ["lag", pre.lag(d, { columns: ["price"] })], ["diff", pre.diff(d, { columns: ["price"] })], ["rolling", pre.rolling(d, { columns: ["price"] })],
      ["date_difference", pre.dateDifference(d, { columns: ["end"], other: "start" })],
    ];
    for (const [id, run] of cases) for (const name of await made(run)) expect(describeOperation(id).summary, id).toContain(name);
  });

  it("the seed of a script's split can be a number", () => {
    const s = new DataScript("s");
    s.output = { mode: "train_test", percentages: [80, 20], stratifyBy: null, seed: 42 };
    expect(s.output.seed).toBe("42");
  });
});

describe("new rows and the target", () => {
  const text = `a,b,c,y,k\n${Array.from({ length: 30 }, (_, i) => `${i % 7 ? i : ""},${(i * 37) % 11},${["x", "y", "z"][i % 3]},${3 * i + (i % 4)},${i % 2 ? "yes" : "no"}`).join("\n")}\n`;
  const impute = { columns: ["a"], strategy: "mean" } as const;

  it("a step that names the target with other columns: new rows without the answer get the same prediction", async () => {
    const d = await Dataset.fromText(text);
    const rows = d.rows().map(({ y: _y, ...r }) => r);
    const plain = await new Ridge().train("y", d, { script: new DataScript().add("impute_simple", impute).add("keep_columns", { columns: ["a", "b", "y"] }), protocol: { kind: "none" } });
    const expected = (await plain.model.predict(d, { dataState: "raw" })).predictions;
    expect((await plain.model.predict(rows)).predictions).toEqual(expected);
    for (const [op, options] of [["impute_simple", { columns: ["a", "y"], strategy: "mean" }], ["cast", { columns: ["b", "y"], to: "Float" }], ["missing_indicator", { columns: ["b", "y"] }]] as const) {
      const script = new DataScript().add("impute_simple", impute).add(op, options as never).add("keep_columns", { columns: ["a", "b", "y"] });
      const { model } = await new Ridge().train("y", d, { script, protocol: { kind: "none" } });
      const loaded = await Model.fromJSON(model.toJSON());
      expect((await loaded.predict(rows)).predictions, op).toEqual(expected);
      expect((await loaded.predict(rows[3]!)).predictions, op).toEqual([expected[3]]);
    }
  });

  it("a script that changes the target: other classes are refused clearly, another unit is said", async () => {
    const d = await Dataset.fromText(text);
    await expect(new LogisticRegression().train("k", d, { script: new DataScript().add("encode_ordinal", { columns: ["k"] }).add("keep_columns", { columns: ["b", "k"] }) })).rejects.toThrow(/changes the classes of the target "k".*Data\.run/);
    await expect(new LogisticRegression().train("c", d, { script: new DataScript().add("recode", { columns: ["c"], mapping: { z: "other" } }).add("keep_columns", { columns: ["b", "c"] }) })).rejects.toThrow(/\(other is none of x, y, z\)/);
    const scaled = await new Ridge().train("y", d, { script: new DataScript().add("scale_standard", { columns: ["y"] }).add("keep_columns", { columns: ["b", "y"] }) });
    expect(scaled.warnings.filter((w) => /in its new unit/.test(w))).toHaveLength(1);
    expect((await new Ridge().train("y", d, { script: new DataScript().add("scale_standard", { columns: ["b"] }).add("keep_columns", { columns: ["b", "y"] }) })).warnings.filter((w) => /new unit/.test(w))).toEqual([]);
  });

  it("a file already prepared, where a text became numbers under the same name", async () => {
    const d = await Dataset.fromText(text);
    const script = new DataScript().add("drop_columns", { columns: ["k"] }).add("impute_simple", impute).add("encode_ordinal", { columns: ["c"] }).add("polynomial_features", { columns: ["b"], degree: 2 });
    const { model } = await new Ridge().train("y", d, { script, protocol: { kind: "none" } });
    const file = path.join(tmpDir("prepared"), "prepared.csv");
    fs.writeFileSync(file, ((await script.run(d)) as Dataset).toCsvText());
    const expected = (await model.predict(d.rows())).predictions as number[];
    const got = await model.predict(file, { dataState: "preprocessed" });
    expect(got.metadata.preprocessing!.mode).toBe("skip");
    got.predictions.forEach((v, i) => expect(v as number).toBeCloseTo(expected[i]!, 9));
    // Nothing says with which values the file was prepared: refused, unless the caller says it.
    await expect(model.predict(file)).rejects.toThrow(/looks already prepared: the data has columns that only the preparation makes \(b\^2\).*dataState: "preprocessed"/);
  });
});
