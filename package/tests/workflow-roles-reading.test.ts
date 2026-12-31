/** Faults that a training or a prediction must never have again: a role ignored, a future row learned from, a new file read otherwise. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { DataScript, Dataset, LinearRegression, Model, Ridge } from "../src/index";

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-roles-"));
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));
const file = (name: string, text: string) => { fs.writeFileSync(path.join(dir, name), text); return path.join(dir, name); };
const rows = Array.from({ length: 60 }, (_, i) => ({ a: (i * 37) % 60, b: ((i * 17) % 23) / 3, k: i % 2 ? "x" : "y", w: 1 + (i % 4), g: `g${i % 10}`, n: i, y: ((i * 37) % 60) * 2 + ((i * 17) % 23) + ((i * 7) % 11) }));
const script = () => new DataScript().add("one_hot", { columns: ["k"], drop: "first" });
const none = { protocol: { kind: "none" } } as const;
const coefficients = (r: { introspection: unknown }) => (r.introspection as { coefficients: Record<string, number> }).coefficients;

describe("the roles of the columns", () => {
  it.each(["weight", "group", "time", "stratify"] as const)("a column with the role %s is not a feature, with or without a script", async (role) => {
    const d = (await Dataset.fromRows(rows)).setRoles({ w: "exclude", g: "exclude", n: "exclude", [{ weight: "w", group: "g", time: "n", stratify: "g" }[role]]: role });
    expect((await new LinearRegression().train("y", d, { ...none, script: script() })).features.sort()).toEqual(["a", "b", "k_y"]);
    expect((await new LinearRegression().train("y", d, { ...none, features: { exclude: ["k"] } })).features).toEqual(["a", "b"]);
  });
  it("a weight counts as the row written several times", async () => {
    const pick = (r: (typeof rows)[number]) => ({ a: r.a, b: r.b, y: r.y });
    const weighted = await new Ridge({ alpha: 2 }).train("y", await Dataset.fromRows(rows.map((r) => ({ ...pick(r), w: r.w })), { roles: { w: "weight" } }), none);
    const repeated = await new Ridge({ alpha: 2 }).train("y", await Dataset.fromRows(rows.flatMap((r) => Array.from({ length: r.w }, () => pick(r)))), none);
    for (const c of ["a", "b"]) expect(coefficients(weighted)[c]).toBeCloseTo(coefficients(repeated)[c]!, 9);
  });
  it("a missing or negative weight, or a weight as a feature, is refused", async () => {
    for (const bad of [null, -1]) {
      const d = await Dataset.fromRows(rows.map((r) => ({ a: r.a, y: r.y, w: r.n === 5 ? bad : 1 })), { roles: { w: "weight" } });
      await expect(new LinearRegression().train("y", d, none)).rejects.toThrow(/row 5/);
    }
    const d = await Dataset.fromRows(rows, { roles: { w: "weight" } });
    await expect(new LinearRegression().train("y", d, { ...none, features: { include: ["a", "w"] } })).rejects.toThrow(/role "weight"/);
  });
  it("a rule on every number leaves the weights as they are", async () => {
    const d = await Dataset.fromRows(rows, { roles: { w: "weight" } });
    const out = (await new DataScript().add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } }).run(d)) as Dataset;
    expect(out.rows().map((r) => r.w)).toEqual(rows.map((r) => r.w));
    const without = (await new DataScript().add("drop_columns", { columns: { rules: [{ by: "role", roles: ["weight"] }] } }).run(d)) as Dataset;
    expect(without.columns.map((c) => c.name)).not.toContain("w");
  });
});

it("time_series_cv with a script: no future row in the training", async () => {
  const d = (await Dataset.fromRows(rows)).setRoles({ n: "time", w: "exclude", g: "exclude" });
  const r = await new LinearRegression().train("y", d, { script: script(), protocol: { kind: "time_series_cv", nFolds: 4 } });
  expect(r.splits.map((s) => s.nTrain)).toEqual([12, 24, 36, 48]);
});

it("steps that read the rows around: said at the prediction", async () => {
  const s = new DataScript().add("lag", { columns: ["a"] }).add("impute_simple", { columns: ["a_lag1"] }).add("keep_columns", { columns: ["a", "a_lag1"] });
  const { model } = await new LinearRegression().train("y", await Dataset.fromRows(rows), { ...none, script: s });
  expect((await model.predict(rows.slice(0, 3))).warnings.join()).toMatch(/in order/);
});

describe("a new file is read as the one of the training", () => {
  const comma = (v: number) => v.toFixed(2).replace(".", ",");
  const train = file("train.csv", `v;w;y\n${rows.map((r) => `${comma(r.n * 1.37 + 0.5)};${r.w};${r.n}`).join("\n")}\n`);
  it("1,234 alone, after a training with decimal commas", async () => {
    const { model } = await new LinearRegression().train("y", await Dataset.load(train), none);
    const loaded = await Model.fromJSON(model.toJSON());
    const [found, expected] = [await loaded.predict(file("one.csv", "v;w\n1,234;1\n")), await loaded.predict({ v: 1.234, w: 1 })];
    expect(found.predictions).toEqual(expected.predictions);
    // A file with a point, without doubt, is still read.
    expect((await loaded.predict(file("point.csv", "v,w\n1.87,1\n"))).predictions).toEqual((await loaded.predict({ v: 1.87, w: 1 })).predictions);
  });
  it("words for missing values, by table and by column", async () => {
    const text = `v,k,y\n${rows.map((r) => `${r.n % 9 === 3 ? -999 : r.a},${r.k === "x" ? "NA" : "EU"},${r.y}`).join("\n")}\n`;
    const d = await Dataset.load(file("holes.csv", text), { missingTokens: [""], columnMissingTokens: { v: ["-999"], y: ["?"] } });
    const s = new DataScript().add("impute_simple", { columns: ["v"] }).add("one_hot", { columns: ["k"], missing: "ignore" });
    const { model } = await new LinearRegression().train("y", d, { ...none, script: s });
    expect((await model.predict(file("next.csv", "v,k\n-999,NA\n5,EU\n"))).predictions).toEqual((await model.predict([{ v: null, k: "NA" }, { v: 5, k: "EU" }])).predictions);
  });
  it("rows given as objects leave no reading in the model", async () => {
    const { model } = await new LinearRegression().train("y", await Dataset.fromRows(rows.map(({ a, b, y }) => ({ a, b, y }))), none);
    expect(JSON.stringify(model.toJSON())).not.toContain('"reading"');
    expect((await model.predict(file("plain.csv", "a,b\n3,1234.5\n"))).predictions).toEqual((await model.predict({ a: 3, b: 1234.5 })).predictions);
  });
});
