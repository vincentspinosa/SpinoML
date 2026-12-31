/**
 * What one part hands to the next one: data prepared in several times, validation data, configurations, new rows written
 * in another way, weights, orders. The right answer, or a message: never a false answer in silence.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import path from "node:path";
import { Data, Dataset, DataScript, fixData, type Row, type SplitDatasets } from "../src/data/index";
import { PreprocessingStateError, SchemaMismatchError } from "../src/internal/errors";
import * as pre from "../src/preprocessing/index";
import { CalibratedClassifier, GradientBoostingRegressor, IsolationForest, Lasso, LinearRegression, LogisticRegression, Model, predictMany, RandomForestClassifier, RandomForestRegressor, Ridge, type TrainedModel, type TrainingResult } from "../src/models/index";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir, writeFile } from "./data-helpers";

const dir = tmpDir("hand-overs");
let seed = 7;
const u = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const NONE = { protocol: { kind: "none" }, baselines: false } as const;
/** Rides: kilometres, a load (missing at times), a plan, a day, a price and a class. */
const rides = (n: number, from: number): Row[] => Array.from({ length: n }, (_, i) => {
  const km = Math.round(u() * 300) / 10, load = u() < 0.15 ? null : Math.round(u() * 90) / 10, plan = "ABC"[Math.floor(u() * 3)]!;
  return { ride: from + i, km, load, plan, day: `2024-0${1 + Math.floor(u() * 9)}-1${Math.floor(u() * 10)}`, price: Math.round((5 + 1.7 * km + (load ?? 4) + (plan === "A" ? 6 : 0) + u()) * 100) / 100, late: u() < 0.2 + km / 60 ? "yes" : "no" };
});
const past = rides(160, 1), next = rides(14, 1000);
const text = (rows: Row[]) => `${Object.keys(rows[0]!).join(",")}\n${rows.map((r) => Object.values(r).map((v) => v ?? "").join(",")).join("\n")}\n`;
const asked = next.map(({ price: _p, late: _l, ...r }) => r) as Row[];
let train: Dataset;
let fresh: Dataset;
let file: string;
const first = () => new DataScript("first").add("impute_simple", { columns: ["load"], strategy: "median" }).add("scale_standard", { columns: ["km", "load"] });
const second = () => new DataScript("second").add("one_hot", { columns: ["plan"] });
const both = () => new DataScript("both").add("impute_simple", { columns: ["load"], strategy: "median" }).add("scale_standard", { columns: ["km", "load"] }).add("one_hot", { columns: ["plan"] });
const FEATURES = { include: ["km", "load", "plan"] };
const answers = async (r: TrainingResult, rows: Row[] | Row | string | Dataset = asked, o: object = {}) => (await r.model.predict(rows, null, o)).predictions as number[];
const near = (found: readonly number[], wanted: readonly number[], digits = 9) => {
  expect(found.length).toBe(wanted.length);
  found.forEach((v, i) => expect(v).toBeCloseTo(wanted[i]!, digits));
};

beforeAll(async () => {
  file = writeFile(dir, "next.csv", text(next));
  train = await Dataset.fromText(text(past), { name: "past.csv" });
  fresh = await Dataset.load(file);
});
afterAll(() => SpinoML.close());

describe("data prepared in several times", () => {
  let wanted: number[];
  beforeAll(async () => {
    wanted = await answers(await new Ridge().train("price", train, { ...NONE, script: both(), features: FEATURES }));
  });

  it("one script before the training, another in it: the model prepares new rows with both, from any state", async () => {
    const half = (await Data.run(first(), train)) as Dataset, r = await new Ridge().train("price", half, { ...NONE, script: second(), features: FEATURES });
    near(await answers(r), wanted);
    near(await answers(r, file), wanted);
    near(await answers(r, fresh, { dataState: "raw" }), wanted);
    const split = new DataScript("split").add("impute_simple", { columns: ["load"], strategy: "median" });
    split.output = { mode: "train_val" };
    const parts = (await Data.run(split, train)) as SplitDatasets, s = await new Ridge().train("price", parts.train, { ...NONE, script: second(), features: FEATURES });
    // The validation part has the first steps only: the others are applied to it.
    const o = await s.model.predict(parts.validation!);
    expect(o.metadata.preprocessing).toMatchObject({ mode: "apply", why: "first_steps" });
    const ids = parts.validation!.rows().map((x) => x.ride);
    near(o.predictions as number[], (await answers(s, past.filter((x) => ids.includes(x.ride as number)))));
  });

  it("new rows prepared apart have values of their own: refused, never read as those of the training", async () => {
    const r = await new Ridge().train("price", (await Data.run(both(), train)) as Dataset, { ...NONE, features: { exclude: ["ride", "day", "late"] } });
    near(await answers(r), wanted);
    const apart = (await Data.run(both(), fresh)) as Dataset;
    await expect(r.model.predict(apart)).rejects.toBeInstanceOf(PreprocessingStateError);
    await expect(new Ridge().train("price", (await Data.run(both(), train)) as Dataset, { features: { exclude: ["ride", "day", "late"] }, validationData: apart })).rejects.toThrow(/went through impute_simple, scale_standard, one_hot with values of its own/);
    near(await answers(r, fresh, { dataState: "raw" }), wanted);
  });

  it("tables put together, grouped, or stacked again: the steps after them are kept, those before them are said to be lost", async () => {
    const plans = await Dataset.fromRows([{ plan: "A", fee: 3 }, { plan: "B", fee: 5 }, { plan: "C", fee: 9 }]);
    const table = await pre.join(train, { other: plans, how: "left", leftKeys: ["plan"], rightKeys: ["plan"] });
    const r = await new LinearRegression().train("price", table, { ...NONE, script: first(), features: { include: ["km", "load", "fee"] } }), fee = { A: 3, B: 5, C: 9 } as Record<string, number>;
    expect(r.preprocessing.unknownReason).toBeNull();
    expect((await answers(r, asked.map((x) => ({ ...x, fee: fee[x.plan as string]! })))).every(Number.isFinite)).toBe(true);
    const lost = (await Data.run(new DataScript("l").add("scale_minmax", { columns: ["km"], inputs: ["A"] }).add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["plan"], rightKeys: ["plan"] }), [train, plans])) as Dataset;
    expect((await new LinearRegression().train("price", lost, { ...NONE, features: { include: ["km", "fee"] } })).warnings.join(" ")).toMatch(/scale_minmax.*before several datasets were put together/);
  });

  it("a configuration trains the same model on another dataset: columns by name, roles, script", async () => {
    const r = await new Ridge({ alpha: 3 }).train("price", train.setRoles({ ride: "id", day: "exclude", late: "exclude" }), { ...NONE, script: both() });
    const config = JSON.parse(JSON.stringify(r.toTrainingConfig())) as object;
    const turned = await Dataset.fromText(text(past.map((x) => Object.fromEntries(Object.entries(x).reverse()) as Row)));
    const again = await new Ridge({ alpha: 3 }).train(undefined, turned, { config: config as never });
    near(await answers(again), await answers(r));
    expect(again.warnings.join(" ")).not.toMatch(/other settings/);
    // It holds the choices of the training, not the settings of the model.
    expect((await new Ridge().train(undefined, turned, { config: config as never })).warnings.join(" ")).toMatch(/other settings: alpha 3 \(1 here\)/);
  });
});

describe("new rows written in another way", () => {
  let model: TrainedModel;
  let wanted: number[];
  beforeAll(async () => {
    model = (await new Ridge().train("price", train, { ...NONE, script: new DataScript("d").add("date_parts", { columns: ["day"], parts: ["month", "dayofweek"], dropOriginal: true } as never), features: { include: ["km", "day"] } })).model;
    wanted = (await model.predict(file)).predictions as number[];
  });

  it("days as Date objects: of this clock, of UTC, or sent as JSON", async () => {
    const day = (r: Row) => String(r.day).split("-").map(Number) as [number, number, number];
    for (const rows of [
      asked.map((r) => ({ ...r, day: new Date(day(r)[0], day(r)[1] - 1, day(r)[2]) })),
      asked.map((r) => ({ ...r, day: new Date(String(r.day)) })),
      JSON.parse(JSON.stringify(asked.map((r) => ({ ...r, day: new Date(String(r.day)) })))) as Row[],
    ]) near((await model.predict(rows as never)).predictions as number[], wanted);
  });

  it("another unit is refused, a unit left out is said, true and false have the words of a file", async () => {
    const kg = await Dataset.fromText("w,box,y\n1.5 kg,yes,3\n2.5 kg,no,5\n4.0 kg,yes,8\n7.5 kg,no,15\n3.0 kg,yes,6\n5.0 kg,no,10\n"), m = (await new Ridge().train("y", kg, NONE)).model;
    const one = async (t: string) => m.predict(await Dataset.fromText(t));
    const good = (await one("w,box\n2.5 kg,no\n3.5 kg,yes\n")).predictions as number[];
    await expect(one("w,box\n2.5 lb,no\n3.5 lb,yes\n")).rejects.toThrow(/"w" is in "lb" here and in "kg" in the training data/);
    near((await one("w,box\n2.5,no\n3.5,yes\n")).predictions as number[], good);
    for (const [no, yes] of [["no", "yes"], ["false", "true"], [false, true], [0, 1]]) near((await m.predict([{ w: 2.5, box: no }, { w: 3.5, box: yes }] as never)).predictions as number[], good);
    await expect(m.predict([{ w: 2.5, box: "perhaps" }])).rejects.toBeInstanceOf(SchemaMismatchError);
  });

  it("a key written in another way is refused, or said: never a missing value in silence", async () => {
    const m = (await new Ridge().train("price", train, { ...NONE, script: both(), features: FEATURES })).model, { load: _l, ...row } = asked[0]!;
    await expect(m.predict({ ...row, Load: 3 })).rejects.toThrow(/the model reads "load", and the rows have "Load"/);
    expect((await m.predict({ ...row, laod: 3 })).warnings.join(" ")).toMatch(/No row has "load": it was read as a missing value\. Did you mean "laod"\?/);
    expect((await m.predict(row)).warnings.join(" ")).toMatch(/No row has "load": it was read as a missing value, that the preparation of the model fills\./);
  });

  it("a file read without the options of the training file is refused, with these options", async () => {
    const eu = await Dataset.fromText("w;y\n1,250;3\n2,750;5\n4,125;8\n7,500;15\n", { separator: ";", decimal: "," }), m = (await new Ridge().train("y", eu, NONE)).model;
    const bytes = new TextEncoder().encode("w;y\n19,710;1\n");
    await expect(Dataset.fromBuffer(bytes).then((d) => m.predict(d))).rejects.toThrow(/19710 here and 19\.71 with the options of the training file/);
    near((await m.predict(await Dataset.fromBuffer(bytes, { separator: ";", decimal: "," }))).predictions as number[], (await m.predict([{ w: 19.71 }])).predictions as number[]);
  });

  it("a training file repaired by fixData: new files written as before the repair, or as after it", async () => {
    const [comma, day] = [(v: number) => String(v).replace(".", ","), (r: Row) => String(r.day).split("-").reverse().join("/")];
    const rows = past.map((r, i) => ({ ...r, load: i % 9 ? Number(r.load ?? 4) : null })) as Row[], old = (list: Row[]) => `load;day;price\n${list.map((r) => `${r.load === null ? "-999" : `${comma(Number(r.load))} kg`};${day(r)};${comma(Number(r.price))}`).join("\n")}\n`;
    const how = { missing: ["-999"], dates: { day: "DD/MM/YYYY" }, units: { load: { kg: 1, lb: 0.4536 } } } as const satisfies object;
    const { dataset } = await fixData(writeFile(dir, "old.csv", old(rows)), null, how as never), script = new DataScript("r").add("impute_simple", { columns: ["load"], strategy: "median" }).add("date_parts", { columns: ["day"], parts: ["month"], dropOriginal: true });
    const m = (await new Ridge().train("price", dataset, { ...NONE, script })).model, few = rows.slice(0, 12), want = (await m.predict(few.map((r) => ({ load: r.load, day: r.day })) as never)).predictions as number[];
    near((await m.predict(writeFile(dir, "old_new.csv", old(few)))).predictions as number[], want);
    near((await m.predict((await fixData(path.join(dir, "old_new.csv"), path.join(dir, "fixed_new.csv"), how as never)).dataset, null, { dataState: "raw" })).predictions as number[], want);
    near((await m.predict(path.join(dir, "fixed_new.csv"))).predictions as number[], want);
    await expect(m.predict(writeFile(dir, "lb.csv", old(few).replaceAll(" kg", " lb")))).rejects.toThrow(/in "lb" here and in "kg" in the training data: convert it first, with fixData/);
    await expect(Dataset.load(path.join(dir, "old_new.csv")).then((d) => m.predict(d))).rejects.toThrow(/is not read as the training file/);
    // "1.234,5" before the repair, 1234.5 after it: "1.234" alone can be both.
    const big = (await fixData(writeFile(dir, "big.csv", `a;b;y\n${past.map((r, i) => `1.${100 + i},5;${Number(r.ride) % 7};${2 * i}`).join("\n")}\n`), null)).dataset, two = (await new Ridge().train("y", big, NONE)).model;
    await expect(two.predict(writeFile(dir, "two.csv", "a;b\n1.234;3\n"))).rejects.toThrow(/can be read in two ways/);
    near((await two.predict(writeFile(dir, "three.csv", "a;b\n1.234,0;3\n"))).predictions as number[], (await two.predict([{ a: 1234, b: 3 }])).predictions as number[]);
  });

  it("columns named as a program or JavaScript names things keep their own values", async () => {
    for (const names of [["c0002", "c0001"], ["constructor", "toString"], ["1", "0"]] as const) {
      const table = (rows: Row[], order: readonly [number, number]) => Dataset.fromText([`${names[order[0]]},${names[order[1]]},y`, ...rows.map((r) => `${[r.km, r.ride][order[0]]},${[r.km, r.ride][order[1]]},${r.price}`)].join("\n"));
      const m = (await new LinearRegression().train("y", await table(past, [0, 1]), NONE)).model, a = (await m.predict(await table(next, [0, 1]))).predictions as number[];
      near((await m.predict(await table(next, [1, 0]))).predictions as number[], a);
      near((await m.predict(next.map((r) => ({ [names[1]]: r.ride, [names[0]]: r.km })) as never)).predictions as number[], a);
    }
  });
});

describe("rows: their weight, their order, their answer", () => {
  it("rows without an answer, or that weigh 0, teach nothing", async () => {
    const zero = await Dataset.fromRows(past.map((r, i) => ({ ...r, w: i % 5 ? 1 + (i % 3) : 0 }))), kept = await Dataset.fromRows(past.flatMap((r, i) => (i % 5 ? [{ ...r, w: 1 + (i % 3) }] : []))), holes = await Dataset.fromRows(past.map((r, i) => (i % 5 ? r : { ...r, price: null }))), rest = await Dataset.fromRows(past.filter((_, i) => i % 5));
    for (const m of [() => new RandomForestRegressor({ nEstimators: 1, bootstrap: false, minSamplesLeaf: 20 }), () => new GradientBoostingRegressor({ nEstimators: 5, minSamplesLeaf: 20 }), () => new LinearRegression()]) {
      const o = { ...NONE, features: { include: ["km", "ride"] } };
      near(await answers(await m().train("price", zero.setRoles({ w: "weight" }), o)), await answers(await m().train("price", kept.setRoles({ w: "weight" }), o)));
      const r = await m().train("price", holes, o);
      near(await answers(r), await answers(await m().train("price", rest, o)));
      expect(r.warnings.join(" ")).toMatch(/32 row\(s\) without a target were left out/);
    }
  });

  it("a step that reads the row before says when the rows are not in the order of time; a column of the answer is said", async () => {
    const o = { ...NONE, features: { include: ["km"] } };
    const days = await Dataset.fromRows(past.map((r, i) => ({ day: new Date(Date.UTC(2024, 0, 1 + i)).toISOString().slice(0, 10), km: r.km, price: r.price }))), mixed = await Dataset.fromRows(days.rows().map((_, i, all) => all[(i * 37) % all.length]!));
    const lag = () => new DataScript("lag").add("lag", { columns: ["km"], periods: 1 }).add("impute_simple", { columns: ["km_lag1"] });
    const said = async (d: Dataset) => (await new Ridge().train("price", d.setRoles({ day: "time" }), { ...o, script: lag() }).catch((e: Error) => ({ warnings: [e.message] }))).warnings.join(" ");
    expect(await said(mixed)).toMatch(/order/i);
    expect(await said(days)).not.toMatch(/not in the order/i);
    const copy = await Dataset.fromRows(past.map((r) => ({ km: r.km, price: r.price, paid: Number(r.price) * 2 })));
    expect((await new Ridge().train("price", copy)).warnings.join(" ")).toMatch(/paid/);
  });

  it("at 0.5 and 0.5, the class of the model itself; a threshold decides only when it is asked", async () => {
    const tie = await Dataset.fromRows(Array.from({ length: 40 }, (_, i) => ({ x: i % 2, y: i % 4 < 2 ? "b" : "a" }))), m = (await new RandomForestClassifier({ nEstimators: 1, bootstrap: false }).train("y", tie, NONE)).model;
    const o = await m.predict([{ x: 0 }, { x: 1 }]);
    expect(o.proba).toEqual([[0.5, 0.5], [0.5, 0.5]]);
    expect(o.predictions).toEqual(["a", "a"]);
  });

  it("a file is read with the types of each training", async () => {
    const rows = past.map((r) => ({ km: r.km, zip: 1000 + (Number(r.ride) % 9), price: r.price })), csv = (r: Row[]) => text(r), o = { ...NONE, script: new DataScript("z").add("one_hot", { columns: ["zip"] }) };
    const words = (await new Ridge().train("price", await Dataset.fromText(csv(rows), { columns: [{ name: "zip", type: "Categorical" }] }), o)).model, number = (await new Ridge().train("price", await Dataset.fromText(csv(rows), { columns: [{ name: "zip", type: "Integer" }] }), NONE)).model, zips = writeFile(dir, "zips.csv", csv(rows.slice(0, 9)));
    // One dataset cannot have a column of numbers and of categories: refused, and each model reads the file alone.
    await expect(predictMany([number, words], zips)).rejects.toBeInstanceOf(SchemaMismatchError);
    near((await number.predict(zips)).predictions as number[], (await number.predict(rows.slice(0, 9))).predictions as number[]);
    near((await words.predict(zips)).predictions as number[], (await words.predict(rows.slice(0, 9))).predictions as number[]);
  });
});

describe("settings at their limits", () => {
  const table = () => Dataset.fromRows(past.map((r) => ({ a: 5000 + Number(r.km) / 100, b: Number(r.ride) * 1e4, c: Number(r.load ?? 4) * 1e-4, price: r.price, late: r.late, plan: r.plan })));
  const ask = next.map((r) => ({ a: 5000 + Number(r.km) / 100, b: Number(r.ride) * 10, c: Number(r.load ?? 4) * 1e-4 })), o = { ...NONE, features: { include: ["a", "b", "c"] } };

  it("without a penalty, Ridge and Lasso are the linear regression", async () => {
    const d = await table(), wanted = await answers(await new LinearRegression().train("price", d, o), ask);
    for (const m of [new Ridge({ alpha: 0 }), new Lasso({ alpha: 0 })]) near(await answers(await m.train("price", d, o), ask), wanted, 6);
    const positive = (await new Lasso({ alpha: 0, positive: true }).train("price", d, o)).model.toJSON() as { algorithmState: { state: { coef: number[] } } };
    expect(positive.algorithmState.state.coef.every((v) => v >= 0)).toBe(true);
  });

  it("logistic regression reaches its solution whatever the sizes of the columns, for each penalty", async () => {
    const d = await table(), X = d.rows().map((r) => [Number(r.a), Number(r.b), Number(r.c)]);
    for (const [target, settings] of [["late", {}], ["plan", {}], ["late", { classWeight: "balanced" }], ["plan", { multiClass: "ovr", classWeight: "balanced" }], ["late", { penalty: "l1", C: 1e4 }]] as const) {
      const r = await new LogisticRegression(settings as never).train(target, d, o), s = (r.model.toJSON() as unknown as { algorithmState: { state: { coef: number[]; intercept: number[] } } }).algorithmState.state, labels = r.labels!, y = d.rows().map((x) => String(x[target])), C = "C" in settings ? settings.C : 1;
      const K = s.intercept.length, score = (x: number[], k: number) => x.reduce((a, v, j) => a + v * s.coef[k * 3 + j]!, s.intercept[k]!), one = (z: number) => 1 / (1 + Math.exp(-z));
      const ovr = "multiClass" in settings, share = (c: string) => y.filter((v) => v === c).length;
      for (let k = 0; k < K; k++) {
        const mine = K === 1 ? labels[1]! : labels[k]!;
        const p = X.map((x) => (K === 1 || ovr ? one(score(x, k)) : 1 / Array.from({ length: K }, (_, q) => Math.exp(score(x, q) - score(x, k))).reduce((a, b) => a + b, 0)));
        const w = y.map((v) => ("classWeight" in settings ? y.length / (2 * (v === mine ? share(mine) : y.length - share(mine))) : 1));
        const slope = (v: (x: number[]) => number) => p.reduce((a, q, i) => a + w[i]! * (q - (y[i] === mine ? 1 : 0)) * v(X[i]!), 0);
        // At the solution the slope of the loss is 0 for the intercept, and the penalty's for each coefficient.
        expect(Math.abs(slope(() => 1))).toBeLessThan("penalty" in settings ? 1e-4 : 1e-5);
        for (let j = 0; j < 3; j++) {
          const mean = X.reduce((a, x) => a + x[j]!, 0) / X.length, size = Math.hypot(Math.sqrt(X.reduce((a, x) => a + (x[j]! - mean) ** 2, 0) / X.length), 1 / Math.sqrt(C * X.length)), c = s.coef[k * 3 + j]!, g = slope((x) => x[j]! - mean);
          const left = !("penalty" in settings) ? g + c / C : c === 0 ? Math.max(0, Math.abs(g) - 1 / C) : g + Math.sign(c) / C;
          expect(Math.abs(left) / size).toBeLessThan("penalty" in settings ? 1e-4 : 1e-5);
        }
      }
    }
  });

  it("strange rows: a row whose score is the limit itself is not strange", async () => {
    const alike = await Dataset.fromRows(Array.from({ length: 8 }, (_, i) => ({ x: i % 3, y: (i % 3) * 5 })));
    for (const contamination of [0.01, 0.05]) for (const nEstimators of [1, 20]) expect((await (await new IsolationForest({ contamination, nEstimators }).train(null, alike)).model.predict(alike)).predictions).toEqual(Array.from({ length: 8 }, () => 1));
  });

  it("probabilities are corrected from the scores of a boosting, not from its probabilities", async () => {
    const d = await Dataset.fromRows(past.map((r) => ({ km: r.km, ride: r.ride, late: r.late }))), r = await new CalibratedClassifier({ baseAlgorithm: "gradient_boosting_classifier", cvFolds: 3 } as never).train("late", d, NONE);
    expect((r.model.toJSON() as unknown as { algorithmState: { state: { response: string } } }).algorithmState.state.response).toBe("decision");
  });

  it("an option that has no effect is refused", async () => {
    await expect(Promise.resolve().then(() => new DataScript("x").add("log", { columns: ["km"], base: "log1p", shift: 2 }))).rejects.toThrow(/"shift" applies only when "base"/);
  });
});
