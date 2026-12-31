/**
 * New data, from the file to the answers of a model, against pandas, scikit-learn and NumPy: e2e/inference.py reads the same two files
 * and does the same steps without SpinoML. Each model, each preparation that learns values from the training data, each way to give
 * new data, and data that is already prepared. Every model is saved and loaded again before it answers.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { runReference } from "../../tests/accuracy/python";
import { Dataset, DataScript, type SplitDatasets } from "../src/data/index";
import { CalibratedClassifier, DummyClassifier, DummyRegressor, GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest, KMeans, Lasso, LinearRegression, LogisticRegression, MLP, Model, RandomForestClassifier, RandomForestRegressor, Ridge, type TrainedModel } from "../src/models/index";
import { PreprocessingStateError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir } from "./data-helpers";

const dir = tmpDir("inference");
const [trainFile, newFile] = [path.join(dir, "customers.csv"), path.join(dir, "new_customers.csv")];
type Row = Record<string, string | number | null>;

// The customers of a shop. The new ones hold the difficult cases: missing values, a city never seen, no city, an income out of range,
// a column that the training did not have, the columns in another order, and no answer.
let seed = 20261230;
const u = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const round = (v: number, digits: number) => Math.round(v * 10 ** digits) / 10 ** digits;
function customer(i: number): Row {
  const [age, income, visits, rate] = [round(18 + u() * 60, 2), round(15000 + u() * 75000, 2), Math.floor(u() * 31), round(u(), 4)];
  const [city, plan] = [u() < 0.02 ? "Brest" : ["Lille", "Lyon", "Nice", "Paris"][Math.floor(u() * 4)]!, ["basic", "plus", "pro"][Math.floor(u() * 3)]!];
  const spent = round(40 + age * 1.1 + income / 700 + visits * 3 + rate * 50 + (city === "Paris" ? 30 : 0) + (plan === "pro" ? 25 : 0) + u() * 25, 2);
  const tax = round(income * 0.31 + u() * 900, 2);
  return { id: 1000 + i, age: u() < 0.08 ? null : age, income: u() < 0.08 ? null : income, visits, rate, city, plan, tax, spent, stars: round(spent / 100, 3), buys: spent + u() * 40 > 215 ? "yes" : "no", group: spent < 170 ? "A" : spent < 235 ? "B" : "C" };
}
const past = Array.from({ length: 400 }, (_, i) => customer(i));
const fresh: Row[] = Array.from({ length: 40 }, (_, i) => {
  const { spent: _s, stars: _t, buys: _b, group: _g, ...c } = customer(9000 + i);
  return Object.fromEntries(Object.entries({ ...c, comment: `call ${i}`, ...(i === 3 ? { city: "Oslo" } : i === 7 ? { city: null } : i === 11 ? { income: 260000 } : i === 15 ? { age: null, income: null } : {}) }).reverse());
});
const csv = (rows: Row[]) => `${[Object.keys(rows[0]!), ...rows.map((r) => Object.values(r).map((v) => v ?? ""))].map((l) => l.join(",")).join("\n")}\n`;

const NUM = ["age", "income", "visits", "rate"];
const CAT = ["city", "plan"];
type Step = [string, Record<string, unknown>];
const median: Step = ["impute_simple", { columns: NUM, strategy: "median" }];
const oneHot: Step = ["one_hot", { columns: CAT, handleUnknown: "ignore", missing: "ignore" }];
const usual: Step[] = [median, ["scale_standard", { columns: NUM }], oneHot];
const script = (steps: Step[]) => steps.reduce((s, [id, o]) => s.add(id, o as never), new DataScript("prepare"));

const steady = { nEstimators: 3, bootstrap: false, maxFeatures: "all" as const, maxDepth: 6, minSamplesLeaf: 20 };
const mlp = { hiddenLayers: [6, 4], hiddenActivation: "tanh" as const, epochs: 400, learningRate: 0.02, batchSize: 400, shuffle: false, seed: 7 };
const exact = { C: 1, tol: 1e-12, maxIter: 100000 };
const MODELS: Record<string, [string | null, Model]> = {
  LinearRegression: ["spent", new LinearRegression()],
  Ridge: ["spent", new Ridge({ alpha: 2 })],
  Lasso: ["spent", new Lasso({ alpha: 0.5, tol: 1e-14, maxIter: 1000000 })],
  LogisticRegression: ["group", new LogisticRegression(exact)],
  RandomForestRegressor: ["spent", new RandomForestRegressor(steady)],
  RandomForestClassifier: ["group", new RandomForestClassifier(steady)],
  GradientBoostingRegressor: ["spent", new GradientBoostingRegressor({ minSamplesLeaf: 20 })],
  GradientBoostingClassifier: ["buys", new GradientBoostingClassifier({ minSamplesLeaf: 20 })],
  MLP: ["stars", new MLP(mlp)],
  KMeans: [null, new KMeans({ nClusters: 3, nInit: 50, tol: 0 })],
  IsolationForest: [null, new IsolationForest({ nEstimators: 50 })],
  CalibratedClassifier: ["buys", new CalibratedClassifier({ baseAlgorithm: "logistic_regression", baseParams: exact })],
  DummyRegressor: ["spent", new DummyRegressor()],
  DummyClassifier: ["group", new DummyClassifier()],
};
const HELPERS: Record<string, [string, Model]> = {
  "MLP before the training": ["stars", new MLP({ ...mlp, epochs: 1, learningRate: 1e-300 })],
  "RandomForestRegressor, with chance": ["spent", new RandomForestRegressor({ nEstimators: 30, seed: 5 })],
  "RandomForestClassifier, with chance": ["group", new RandomForestClassifier({ nEstimators: 30, seed: 5 })],
};
/** The preparations that learn values, with the columns that the model reads. */
const PREPARATIONS: Record<string, [Step[], string[]]> = {
  impute_simple: [[["impute_simple", { columns: NUM, strategy: "mean" }]], NUM],
  impute_knn: [[["impute_knn", { columns: NUM }]], NUM],
  impute_group: [[["impute_group", { columns: ["income"], groupBy: "city", strategy: "median" }], median], NUM],
  scale_standard: [[median, ["scale_standard", { columns: NUM }]], NUM],
  scale_minmax: [[median, ["scale_minmax", { columns: NUM }]], NUM],
  scale_robust: [[median, ["scale_robust", { columns: NUM }]], NUM],
  yeo_johnson: [[median, ["yeo_johnson", { columns: NUM }]], NUM],
  binning: [[median, ["binning", { columns: ["age", "income"] }]], NUM],
  outliers: [[median, ["outliers", { columns: ["income", "visits"] }]], NUM],
  one_hot: [[median, oneHot], [...NUM, ...CAT]],
  encode_ordinal: [[median, ["encode_ordinal", { columns: CAT, handleUnknown: "missing" }], ["impute_simple", { columns: CAT, strategy: "constant", fillValue: "-1" }]], [...NUM, ...CAT]],
  rare_group: [[median, ["rare_group", { columns: ["city"] }], ["one_hot", { columns: ["city"], missing: "ignore" }]], [...NUM, "city"]],
  target_encode: [[median, ["target_encode", { columns: ["city"] }]], [...NUM, "city"]],
  group_stats: [[median, ["group_stats", { columns: ["income"], groupBy: "city" }], ["drop_columns", { columns: ["city"] }], ["impute_simple", { columns: ["income_mean_by_city"] }]], [...NUM, "city"]],
  correlation_filter: [[["impute_simple", { columns: [...NUM, "tax"], strategy: "median" }], ["correlation_filter", { columns: [...NUM, "tax"] }]], [...NUM, "tax"]],
};
const TOLERANCE: Record<string, number> = { LogisticRegression: 1e-8, CalibratedClassifier: 1e-7, Lasso: 1e-9, MLP: 1e-9 };

type Expected = { models: Record<string, number[] | number[][] | { distance: number; better: number; predictions: number[] }>; preparations: Record<string, number[]>; prepared: number[][] };
let expected: Expected;
const models: Record<string, TrainedModel> = {};
const close = (found: readonly unknown[], want: readonly unknown[], tol = 1e-9) => {
  expect(found.flat().length).toBe(want.flat().length);
  found.flat().forEach((v, i) => expect(Math.abs(Number(v) - Number(want.flat()[i])) / Math.max(1, Math.abs(Number(want.flat()[i]))), `value ${i}: ${String(v)} for ${String(want.flat()[i])}`).toBeLessThanOrEqual(tol));
};
/** The new customers, as an application receives them: objects sent as JSON. */
const request = () => JSON.parse(JSON.stringify(fresh)) as Row[];

beforeAll(async () => {
  fs.writeFileSync(trainFile, csv(past));
  fs.writeFileSync(newFile, csv(fresh));
  const train = await Dataset.load(trainFile);
  const learn = async (name: string, target: string | null, model: Model, steps: Step[], include: string[]) => {
    const result = await model.train(target, train, { script: script(steps), features: { include }, protocol: { kind: "none" } });
    models[name] = await Model.load(await result.model.save(path.join(dir, `${name}.json`)));
  };
  for (const [name, [target, model]] of Object.entries({ ...MODELS, ...HELPERS })) await learn(name, target, model, usual, [...NUM, ...CAT]);
  for (const [name, [steps, include]] of Object.entries(PREPARATIONS)) await learn(name, "spent", new Ridge({ alpha: 1 }), steps, include);
  const files = Object.fromEntries(Object.entries(models).map(([k, m]) => [k, JSON.stringify(m)]));
  if (process.env.DUMP) fs.writeFileSync(process.env.DUMP, JSON.stringify({ train: trainFile, new: newFile, files, mlp: { epochs: mlp.epochs, learningRate: mlp.learningRate } }));
  expected = runReference<Expected>("e2e/inference.py", { train: trainFile, new: newFile, files, mlp: { epochs: mlp.epochs, learningRate: mlp.learningRate } });
}, 120_000);
afterAll(() => SpinoML.close());

describe("each model, on new data that is not prepared", () => {
  it.each(Object.keys(MODELS))("%s: the answers of Python", async (name) => {
    const answers = await models[name]!.predict(request());
    const want = expected.models[name]!;
    if (name === "KMeans") {
      const w = want as { distance: number; better: number; predictions: number[] };
      expect(w.distance).toBeLessThan(1e-9);
      expect(w.better).toBe(0);
      expect(answers.predictions).toEqual(w.predictions);
    } else if (name === "IsolationForest") {
      close(answers.scores!, want as number[]);
      expect(answers.predictions).toEqual((want as number[]).map((s) => (s > 0.5 ? -1 : 1)));
    } else close(answers.proba ?? (answers.predictions as number[]), want as number[], TOLERANCE[name]);
    // The customers are not alike: neither are the answers (except those of the two models that look at nothing).
    if (!name.startsWith("Dummy")) expect(new Set((answers.scores ?? answers.proba ?? answers.predictions).flat()).size).toBeGreaterThan(name === "KMeans" ? 2 : 10);
    if (expected.models[`${name}, with chance`]) {
      const chance = await models[`${name}, with chance`]!.predict(request());
      close(chance.proba ?? (chance.predictions as number[]), expected.models[`${name}, with chance`] as number[]);
    }
  });
});

describe("each preparation that learns values, on new data that is not prepared", () => {
  it.each(Object.keys(PREPARATIONS))("%s: the answers of Python", async (name) => {
    // scikit-learn stops its search of the exponent of Yeo-Johnson at 1e-8.
    close((await models[name]!.predict(request())).predictions as number[], expected.preparations[name]!, name === "yeo_johnson" ? 1e-6 : 1e-9);
  });
});

describe("each way to give new data", () => {
  it.each<[string, () => unknown]>([
    ["objects, all together or one at a time", request],
    ["the path of a file", () => newFile],
    ["a dataset", () => Dataset.load(newFile)],
  ])("%s", async (name, give) => {
    const want = expected.models.GradientBoostingRegressor as number[];
    close((await models.GradientBoostingRegressor!.predict((await give()) as never)).predictions as number[], want);
    if (name.startsWith("objects")) for (const [i, row] of request().entries()) close((await models.GradientBoostingRegressor!.predict(row)).predictions as number[], [want[i]]);
  });
});

describe("data that is already prepared", () => {
  let parts: SplitDatasets;
  let model: TrainedModel;
  let want: number[];
  const make = () => script(usual);
  beforeAll(async () => {
    // One script prepares the past customers and the new ones: its values are learned on the past ones only (the training part).
    const rows = [...past, ...fresh.map((r): Row => ({ ...r, spent: 0 }))].map((r) => Object.fromEntries(["id", ...NUM, ...CAT, "spent"].map((c) => [c, r[c]])));
    const all = await Dataset.fromRows(rows as never, { roles: { id: "id" }, target: "spent" });
    parts = (await usual.reduce((s, [id, o]) => s.add(id, o as never), new DataScript("prepare").add("split_temporal", { timeColumn: "id", test: 40 / 440 })).run(all)) as SplitDatasets;
    model = (await new GradientBoostingRegressor({ minSamplesLeaf: 20 }).train("spent", parts.train, { protocol: { kind: "none" } })).model;
    want = expected.models.GradientBoostingRegressor as number[];
  });

  it("by the script of the training, as a dataset: recognised, not prepared twice", async () => {
    const answers = await model.predict(parts.test!);
    expect(answers.metadata.preprocessing!.mode).toBe("skip");
    close(answers.predictions as number[], want);
  });
  it("by the script of the training, as objects: recognised, not prepared twice", async () => {
    const answers = await model.predict(parts.test!.rows());
    expect(answers.metadata.preprocessing!.mode).toBe("skip");
    close(answers.predictions as number[], want);
  });
  it("by the script of the training, in a file: refused, then used as it is when the user says it", async () => {
    const file = await parts.test!.toCsv(path.join(dir, "prepared.csv"));
    await expect(model.predict(file)).rejects.toThrow(PreprocessingStateError);
    close((await model.predict(file, { dataState: "preprocessed" })).predictions as number[], want);
  });
  it("by the user, with a script run on the new data: refused", async () => {
    const own = (await make().run(await Dataset.load(newFile))) as Dataset;
    await expect(model.predict(own)).rejects.toThrow(/with values of its own/);
    await expect(model.predict(own.rows())).rejects.toThrow(/with values of its own/);
  });
  it("by the user, then sent as JSON or read from a file: refused", async () => {
    const own = (await make().run(await Dataset.load(newFile))) as Dataset;
    await expect(model.predict(JSON.parse(JSON.stringify(own.rows())) as never)).rejects.toThrow(/look already prepared/);
    await expect(model.predict(await own.toCsv(path.join(dir, "own.csv")))).rejects.toThrow(/looks already prepared/);
  });
});
