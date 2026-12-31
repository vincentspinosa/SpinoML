/**
 * Data that were prepared, or not: what SpinoML knows of their origin, what their values show, and what it refuses. The answers of a
 * model on rows as they were imported are the reference (inference.test.ts compares them with scikit-learn).
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import path from "node:path";
import { Chart } from "../src/charts/index";
import { Dataset, DataScript, type Row, type SplitDatasets } from "../src/data/index";
import { GradientBoostingRegressor, KMeans, MLP, Model, Ridge, type TrainedModel, type TrainOptions } from "../src/models/index";
import { PreprocessingStateError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir } from "./data-helpers";

const dir = tmpDir("prepared-data");
const NUM = ["age", "income", "visits", "rate"];
const NONE = { protocol: { kind: "none" as const } };
let seed = 7;
const u = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const person = (id: number): Row => {
  const [age, income, visits, rate, city] = [18 + Math.floor(u() * 60), Math.round(15000 + u() * 80000), Math.floor(u() * 31), Math.round(u() * 1000) / 1000, ["Lille", "Lyon", "Nice", "Paris"][Math.floor(u() * 4)]!];
  return { id, age, income: u() < 0.12 ? null : income, visits, rate, city, y: Math.round((20 + age * 1.3 + income / 900 + visits * 4 + rate * 60 + (city === "Paris" ? 25 : 0) + u() * 12) * 100) / 100 };
};
const past = Array.from({ length: 260 }, (_, i) => person(i));
const later = Array.from({ length: 40 }, (_, i) => person(260 + i));
const asked = later.map(({ y: _y, ...r }) => r) as Row[];
const O = { roles: { id: "id" as const }, target: "y" };
const json = (rows: readonly Row[]) => JSON.parse(JSON.stringify(rows)) as Row[];
const usual = (from = new DataScript("prepare")) => from.add("impute_simple", { columns: ["income"], strategy: "median" }).add("scale_standard", { columns: NUM }).add("one_hot", { columns: ["city"] });
const near = (found: readonly unknown[], want: readonly unknown[]) => {
  expect(found.length).toBe(want.length);
  found.forEach((v, i) => expect(v as number).toBeCloseTo(want[i] as number, 8));
};

let train: Dataset;
let parts: SplitDatasets;
let model: TrainedModel;
let right: number[];
beforeAll(async () => {
  train = await Dataset.fromRows(past, O);
  // One script prepares the past rows and the later ones, with the values of the past ones.
  parts = (await usual(new DataScript("prepare").add("split_temporal", { timeColumn: "id", test: 40 / 300 })).run(await Dataset.fromRows([...past, ...later], O))) as SplitDatasets;
  model = (await new Ridge().train("y", train, { ...NONE, script: usual() })).model;
  right = (await model.predict(asked)).predictions as number[];
  near((await (await new Ridge().train("y", parts.train, NONE)).model.predict(parts.test!)).predictions, right);
});
afterAll(() => SpinoML.close());

describe("where the rows come from", () => {
  it("a dataset made from the rows of a prepared one keeps its preparation; changed since, it says so", async () => {
    const again = await new Ridge().train("y", await Dataset.fromRows(parts.train.rows()), { ...NONE, features: { exclude: ["id"] } });
    for (const data of [asked, await Dataset.fromRows(asked), parts.test!, parts.test!.rows(), await Dataset.fromRows(parts.test!.rows())]) near((await again.model.predict(data as never)).predictions, right);
    const rows = parts.train.rows();
    for (const r of rows) r.age = (r.age as number) * 2;
    const changed = await new Ridge().train("y", await Dataset.fromRows(rows), { ...NONE, features: { exclude: ["id"] } });
    expect(changed.warnings.join(" ")).toMatch(/its rows come from a prepared dataset, and were changed since/);
    await expect(changed.model.predict(asked)).rejects.toThrow(/are not prepared like the training data: “income” is .* here/);
  });

  it("two datasets made from rows, joined: each column keeps the role it had in its own dataset", async () => {
    const cities = await Dataset.fromRows([{ city: "Lille", fee: 10, km: 3 }, { city: "Lyon", fee: 20, km: 9 }, { city: "Nice", fee: 30, km: 2 }, { city: "Paris", fee: 40, km: 5 }], { roles: { km: "weight" } });
    const joined = (await new DataScript("j").add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["city"], rightKeys: ["city"] }).run([train, cities])) as Dataset;
    expect(joined.roles).toEqual({ id: "id", age: "feature", income: "feature", visits: "feature", rate: "feature", city: "feature", y: "target", fee: "feature", km: "weight" });
  });

  it("steps before a join are lost: said by the training, and rows that did not go through them, or in another run, are refused", async () => {
    const zones = await Dataset.fromRows(["Lille", "Lyon", "Nice", "Paris"].map((city, i) => ({ city, fee: 10 + i * i })));
    const script = (split: boolean) => {
      const s = new DataScript("lost").add("impute_simple", { columns: ["income"], inputs: ["A"] }).add("scale_standard", { columns: ["age", "income"], inputs: ["A"] }).add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["city"], rightKeys: ["city"] });
      return split ? s.add("split_temporal", { timeColumn: "id", test: 40 / 300 }) : s;
    };
    const run = (await script(true).run([await Dataset.fromRows([...past, ...later], O), zones])) as SplitDatasets;
    const features = { include: [...NUM, "fee"] };
    const lost = await new Ridge().train("y", run.train, { ...NONE, features });
    expect(lost.warnings.join(" ")).toMatch(/cannot be kept in the model file .*give the other steps as the "script" of train/);
    const own = (await script(false).run([await Dataset.fromRows(asked, { roles: { id: "id" } }), zones])) as Dataset;
    const raw = asked.filter((r) => r.income !== null).map((r) => ({ ...r, fee: 10 }));
    for (const m of [lost.model, await Model.fromJSON(JSON.stringify(lost.model))]) {
      expect((await m.predict(run.test!)).warnings.join(" ")).not.toMatch(/prepared before the training/);
      await expect(m.predict(own)).rejects.toThrow(/went through impute_simple, scale_standard with values of its own/);
      await expect(m.predict(own.rows())).rejects.toBeInstanceOf(PreprocessingStateError);
      await expect(m.predict(raw)).rejects.toThrow(/are not prepared like the training data: “age” is /);
      expect((await m.predict(own, { dataState: "preprocessed" })).predictions).toHaveLength(40);
    }
    const ownLater = (await script(false).run([await Dataset.fromRows(later, O), zones])) as Dataset;
    await expect(new Ridge().train("y", run.train, { features, validationData: ownLater })).rejects.toThrow(/went through impute_simple, scale_standard with values of its own/);
  });
});

describe("what the values show", () => {
  it("rows prepared elsewhere are refused, or predicted with a doubt that is said; dataState answers", async () => {
    const own = (await usual().run(await Dataset.fromRows(asked))) as Dataset;
    await expect(model.predict(json(own.rows()))).rejects.toThrow(/look already prepared: the data has columns that only the preparation makes \(city_Lille/);
    await expect(model.predict(await own.toCsv(path.join(dir, "own.csv")))).rejects.toThrow(/looks already prepared/);
    // Only scales: the same columns, and values that the training never had.
    const scaled = async (d: Dataset) => (await new DataScript("s").add("scale_standard", { columns: NUM }).run(d)) as Dataset;
    const full = await Dataset.fromRows(past.filter((r) => r.income !== null), O);
    const m = (await new Ridge().train("y", full, { ...NONE, features: { include: NUM }, script: new DataScript("s").add("scale_standard", { columns: NUM }) })).model;
    const rows = asked.filter((r) => r.income !== null);
    await expect(m.predict(json((await scaled(await Dataset.fromRows(rows))).rows()))).rejects.toThrow(/look already prepared: “income” is -?\d.* here, and from \d+ to \d+ in the training data/);
    // Missing values filled by hand, and nothing else: the values are possible, the absence of holes is not.
    const filled = await model.predict(asked.map((r) => ({ ...r, income: r.income ?? 50000 })));
    expect(filled.warnings.join(" ")).toMatch(/“income” has no missing value in 40 rows, and \d+ % of the training values were missing: they may be prepared already/);
    expect((await model.predict(asked.map((r) => ({ ...r, income: r.income ?? 50000 })), { dataState: "raw" })).warnings.join(" ")).not.toMatch(/may be prepared/);
  });

  it("rows as they are, even unusual ones, are never taken for prepared ones", async () => {
    const steps: Array<[string, Record<string, unknown>]> = [["scale_standard", {}], ["scale_minmax", {}], ["scale_robust", {}], ["yeo_johnson", {}], ["binning", {}]];
    const full = await Dataset.fromRows(past.filter((r) => r.income !== null), O);
    const rows = asked.filter((r) => r.income !== null);
    const all = (f: (v: number, c: string) => number) => rows.map((r) => ({ ...r, ...Object.fromEntries(NUM.map((c) => [c, f(r[c] as number, c)])) }) as Row);
    const whole = (v: number, c: string) => (c === "rate" ? v : Math.round(v));
    for (const [op, o] of steps) {
      const m = (await new Ridge().train("y", full, { ...NONE, features: { include: NUM }, script: new DataScript("s").add(op, { columns: NUM, ...o }) })).model;
      for (const data of [rows, all((v, c) => whole(v * 0.7, c)), all((v, c) => whole(v * 1.5, c)), all(() => 0), all((v) => v * 3), all((v, c) => (c === "visits" ? -1 : v))]) {
        expect((await m.predict(data)).predictions, op).toHaveLength(rows.length);
        for (const r of data.slice(0, 6)) expect((await m.predict(r)).predictions, op).toHaveLength(1);
      }
    }
  });

  it("a column that no row has is said, and so are rows far from the training data", async () => {
    const { income: _i, ...row } = asked[0]!;
    expect((await model.predict(row)).warnings.join(" ")).toMatch(/No row has "income": it was read as a missing value, that the preparation of the model fills\./);
    // Scaled before SpinoML read them: the model cannot know it.
    const m = (await new Ridge().train("y", await Dataset.fromRows(json(parts.train.rows())), { ...NONE, features: { exclude: ["id"] } })).model;
    const raw = asked.filter((r) => r.income !== null).map((r) => ({ ...r, city_Lille: 0, city_Lyon: 0, city_Nice: 0, city_Paris: 1 }));
    expect((await m.predict(raw)).warnings.join(" ")).toMatch(/These rows are far from the training data: “age” is .* If the training data were prepared before SpinoML read them/);
  });

  it("the file of a model keeps the deciles of the columns that it reads, not those of the others", () => {
    const seen = Object.fromEntries((model.toJSON() as { details: { fittedPipeline: { inputSchema: Array<{ name: string; deciles?: number[] }> } } }).details.fittedPipeline.inputSchema.map((c) => [c.name, c.deciles]));
    expect(seen.age).toHaveLength(11);
    expect([seen.age![0], seen.age![10]]).toEqual([Math.min(...past.map((r) => r.age as number)), Math.max(...past.map((r) => r.age as number))]);
    expect([seen.id, seen.y]).toEqual([undefined, undefined]);
  });
});

describe("the same rules elsewhere", () => {
  it("validation data: as they were imported they are prepared once, already prepared they are refused", async () => {
    const scores = async (validationData: unknown, options: TrainOptions = { script: usual() }, data: Dataset = train) => (await new Ridge().train("y", data, { ...options, validationData } as never)).summary.test!.mae!.mean!;
    const raw = await Dataset.fromRows(later, O);
    const file = await raw.toCsv(path.join(dir, "later.csv"));
    const want = await scores(parts.test!, {}, parts.train);
    for (const given of [raw, file]) {
      expect(await scores(given)).toBeCloseTo(want, 8);
      expect(await scores(given, {}, parts.train)).toBeCloseTo(want, 8);
    }
    const scale = () => new DataScript("s").add("impute_simple", { columns: NUM }).add("scale_standard", { columns: NUM });
    const own = await ((await scale().run(raw)) as Dataset).toCsv(path.join(dir, "later-own.csv"));
    const numbers: TrainOptions = { script: scale(), features: { include: NUM } };
    await expect(scores(own, numbers)).rejects.toThrow(/“later-own.csv” looks already prepared: .* here, and from .* in the training data/);
    await expect(scores(own, { features: { include: NUM } }, (await scale().run(train)) as Dataset)).rejects.toThrow(/looks already prepared/);
  });

  it("charts that predict on other rows prepare them like predict does; charts of rows want the same rows", async () => {
    const result = await new Ridge().train("y", train, { ...NONE, script: usual() });
    const mean = async (rows: Row[], at: number) => {
      const p = (await result.model.predict(rows.map((r) => ({ ...r, visits: at })))).predictions as number[];
      return p.reduce((a, b) => a + b, 0) / p.length;
    };
    const chart = await Chart.create("pdp_ice", { result, dataset: await Dataset.fromRows(asked) }, { columns: ["visits"], options: { gridResolution: 4 } });
    const { grid, average } = chart.data as { grid: number[]; average: number[] };
    for (const [i, v] of grid.entries()) expect(average[i]!).toBeCloseTo(await mean(asked, v), 8);
    await expect(Chart.create("pdp_ice", { result, dataset: (await usual().run(await Dataset.fromRows(asked))) as Dataset }, { columns: ["visits"] })).rejects.toThrow(/with values of its own.*as they were before any preparation/);
    const groups = await new KMeans({ nClusters: 3 }).train(null, (await usual().run(train)) as Dataset, { ...NONE, features: { exclude: ["y"] } });
    const drawn = (await Chart.create("cluster_scatter", { result: groups, dataset: train }, { columns: ["age", "visits"] })).data as { points: number[][] };
    expect(drawn.points.map((p) => p.slice(0, 2))).toEqual(past.map((r) => [r.age, r.visits]));
    await expect(Chart.create("cluster_scatter", { result: groups, dataset: await Dataset.fromRows(asked) }, { columns: ["age", "visits"] })).rejects.toThrow(/"dataset" has 40 rows, and the training 260/);
  });

  it("settings that the data cannot follow say why", async () => {
    await expect(new MLP({ hiddenLayers: Array(8).fill(4) }).train("y", train, { ...NONE, script: usual() })).rejects.toThrow(/"hiddenLayers" holds at most 7 layers \(8 here\)/);
    await expect(new GradientBoostingRegressor({ subsample: 0.1 }).train("rate", await Dataset.fromRows(past.slice(0, 5)), { ...NONE, features: { include: ["age"] } })).rejects.toThrow(/Too few rows for these settings/);
    await expect(new Ridge().train("y", await Dataset.fromRows(past.slice(0, 2)), { features: { include: ["age"] } })).rejects.toThrow(/the data, or a part of the split, has no row/);
    // A tree has no more leaves than rows: its depth does not make it larger.
    expect((await new GradientBoostingRegressor({ maxDepth: 40, nEstimators: 5 }).train("y", train, { ...NONE, features: { include: ["age", "visits"] } })).model.featureNames).toEqual(["age", "visits"]);
  });
});
