/**
 * What an application developer reads: help for every option, the usual names understood, the usual
 * spellings of an option accepted, messages that say what to do, and charts whose parts do not overlap.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { inspect } from "node:util";
import { Dataset, DataScript, describeOperation, listOperations } from "../src/data/index";
import * as pre from "../src/preprocessing/index";
import { GradientBoostingRegressor, KMeans, LogisticRegression, MLP, Ridge, PredictionRun, describeModel, listMetrics, Model } from "../src/models/index";
import { Chart } from "../src/charts/index";
import { OptionError, SchemaMismatchError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";

let d: Dataset;
const rows = Array.from({ length: 60 }, (_, i) => ({ code: i + 1000, x: Math.sin(i) * 3, z: (i * 7) % 11, city: ["Paris", "Lyon", "Nice"][i % 3]!, y: Math.sin(i) * 2 + ((i * 7) % 11), won: i % 2 ? "yes" : "no" }));
beforeAll(async () => {
  d = await Dataset.fromRows(rows, { name: "shop" });
});
afterAll(() => SpinoML.close());

describe("descriptions", () => {
  it("every option of every operation and model has a sentence of help", () => {
    const without = [
      ...listOperations().flatMap((o) => describeOperation(o.opId).parameters.filter((p) => !p.help).map((p) => `${o.opId}.${p.name}`)),
      ...Model.list({ includeBaselines: true }).flatMap((m) => describeModel(m.algorithmId).parameters.filter((p) => !p.help).map((p) => `${m.algorithmId}.${p.name}`)),
    ];
    expect(without).toEqual([]);
  });

  it("describeModel takes the name of the class; every metric says how to read it", () => {
    expect(describeModel("RandomForestClassifier")).toEqual(describeModel("random_forest_classifier"));
    expect(listMetrics().filter((m) => !m.meaning)).toEqual([]);
  });
});

describe("the usual spellings of an option", () => {
  it("sortRows: descending true; recode: an object of values", async () => {
    const s = await pre.sortRows(d, { columns: ["y"], descending: true } as never).catch((e: unknown) => e as Error);
    if (s instanceof Error) throw s;
    const y = s.rows().map((r) => Number(r.y));
    expect(y).toEqual([...y].sort((a, b) => b - a));
    const r = await pre.recode(d, { columns: ["city"], mapping: { Paris: "P", Lyon: "L" } } as never);
    expect(new Set(r.rows().map((x) => x.city))).toEqual(new Set(["P", "L", "Nice"]));
  });

  it("permutationImportance: true", async () => {
    const r = await new Ridge().train("y", d, { features: { include: ["x", "z"] }, permutationImportance: true });
    expect(r.permutationImportance!.features).toEqual(["x", "z"]);
  });
});

describe("messages", () => {
  const says = async (f: () => PromiseLike<unknown>, kind: new (...a: never[]) => Error, text: RegExp) => {
    const e = await Promise.resolve(f()).then(() => null, (x: unknown) => x as Error);
    expect(e).toBeInstanceOf(kind);
    expect(e!.message).toMatch(text);
  };

  it("a step of a script is counted from 1; a function names itself", async () => {
    const script = new DataScript("s").add("scale_minmax", { columns: ["x"] }).add("log", { columns: ["city"] } as never);
    const e = (await script.run(d).then(() => null, (x: unknown) => x)) as Error;
    expect(e.message).toMatch(/step 2/);
    expect(e.message).not.toMatch(/step [01]\b/);
  });

  it("an option that would change nothing is refused, with what to give", async () => {
    await says(() => new MLP({ epochs: 3, nesterov: true, optimizer: "sgd" }).train("y", d, { features: { include: ["x"] } }), OptionError, /nesterov.*momentum/);
    await says(() => new GradientBoostingRegressor({ validationFraction: 0.3 }).train("y", d, { features: { include: ["x"] } }), OptionError, /nIterNoChange/);
  });

  it("columns that are not numbers: what to do is said", async () => {
    await says(() => new Ridge().train("y", d, { features: { include: ["x", "city"] } }), OptionError, /oneHot.*exclude: \["city"\]/);
  });

  it("a script that leaves a column of texts: the same answer, in a training and in a search", async () => {
    const script = new DataScript("Prepare").add("scale_standard", { columns: ["x"] });
    const error = await new Ridge().train("y", d, { script }).then(() => null, (e: unknown) => e);
    expect(error).toBeInstanceOf(OptionError);
    expect((error as Error).message).toMatch(/“city” is not numeric after the script\. Add a step .*one_hot.*exclude: \["city"\]/);
    const search = await new Ridge().search("y", d, { script, spaces: { alpha: [1, 2] } });
    expect(() => search.useBest()).toThrow(/no candidate succeeded.*“city” is not numeric after the script/);
  });

  it("console.log says what a dataset, a script and a prediction run hold", async () => {
    expect(inspect(d)).toBe("Dataset “shop”: 60 rows × 6 columns (code, x, z, city, y, won)");
    expect(inspect(new DataScript("Prepare").add("scale_standard", { columns: ["x"] }).add("one_hot", { columns: ["city"] }))).toBe("DataScript “Prepare”: scale_standard, one_hot");
    expect(inspect(new DataScript("Nothing yet"))).toBe("DataScript “Nothing yet”: no step");
    const { model } = await new Ridge().train("y", d, { features: { include: ["x", "z"] } });
    expect(inspect(await PredictionRun.of([await model.predict(d)]))).toBe("PredictionRun on “shop”: ridge");
  });

  it("a wrong value in a row to predict: the same error as a missing column", async () => {
    const r = await new Ridge().train("y", d, { features: { include: ["x", "z"] } });
    await says(() => r.model.predict({ x: "abc", z: 1 }), SchemaMismatchError, /"x"/);
    await says(() => r.model.predict({ z: 1 }), SchemaMismatchError, /x/);
  });

  it("the usual names of the charts are recognised", async () => {
    for (const [name, kind] of [["scatter", "scatter_trend"], ["boxplot", "box_grouped"], ["Confusion Matrix", "confusion"], ["feature_importance", "importances"]]) await says(() => Chart.create(name!, { dataset: d }), OptionError, new RegExp(`did you mean "${kind}"`));
  });
});

describe("a report and an input schema tell the preparation", () => {
  it("the steps kept in the model, and only the columns it asks for", async () => {
    const s = new DataScript("prep").add("drop_columns", { columns: ["code"] }).add("one_hot", { columns: ["city"] }).add("scale_minmax", { columns: ["x"] });
    const r = await new LogisticRegression().train("won", d, { script: s });
    expect((await r.model.inputSchema()).columns.map((c) => c.name)).toEqual(["x", "z", "city", "y"]);
    const report = await r.toMarkdown();
    expect(report).toMatch(/Preprocessing script/);
    expect(report).toMatch(/One-hot/);
    expect(report).toMatch(/How to read it/);
  });
});

describe("charts in a page", () => {
  type Opt = { grid: { left: number; right: number; top: number; bottom: number }; xAxis: Array<Record<string, unknown>>; yAxis: Array<Record<string, unknown>>; legend?: Array<Record<string, unknown>>; series: Array<{ type: string; symbolSize?: number[]; data: Array<{ value: unknown[] }>; itemStyle?: { color?: string }; lineStyle?: { color?: string } }>; title: Array<{ textStyle: { width: number } }> };
  const optionOf = (c: Chart, size?: { width: number; height: number }) => c.toJSON(size).option as unknown as Opt;

  it("the names of the axes go along them, and the legend has its own room", async () => {
    const km = await new KMeans({ nClusters: 2 }).train(null, d, { features: { include: ["x", "z"] } });
    const c = await Chart.create("cluster_scatter", { result: km }, { columns: ["x", "z"] });
    const o = optionOf(c, { width: 590, height: 340 });
    expect([o.xAxis[0]!.nameLocation, o.yAxis[0]!.nameLocation]).toEqual(["middle", "middle"]);
    // Under the plot: the numbers, the axis name (its gap and its height), then the legend.
    expect(o.grid.bottom).toBeGreaterThanOrEqual(Number(o.xAxis[0]!.nameGap) + 12 + 12);
    expect(o.title[0]!.textStyle.width).toBeLessThan(590);
  });

  it("hexagons follow the size of the element; a wrong size is said", async () => {
    const c = await Chart.create("hexbin", { dataset: d }, { columns: ["x", "z"] });
    const [small, large] = [optionOf(c, { width: 400, height: 300 }), optionOf(c, { width: 1200, height: 300 })];
    expect(large.series[0]!.symbolSize![0]!).toBeGreaterThan(small.series[0]!.symbolSize![0]! * 2.5);
    expect(() => c.toJSON({ width: 0 })).toThrow(OptionError);
    expect(JSON.parse(JSON.stringify(c)).option).toEqual(JSON.parse(JSON.stringify(c.toJSON())).option);
  });

  it("metric_bars: bars from 0, one line per metric, the value written", async () => {
    const r = await new Ridge().train("y", d, { features: { include: ["x", "z"] } });
    const o = optionOf(await Chart.create("metric_bars", { result: r }));
    expect(Number(o.xAxis[0]!.min)).toBeLessThanOrEqual(0);
    expect((o.yAxis[0]!.data as string[]).length).toBe(Object.keys(r.summary.test!).length);
    for (const s of o.series) for (const p of s.data) expect(Math.abs(p.value[2] as number)).toBeLessThanOrEqual(1);
  });

  it("every category is named; a dashed line keeps its colour in the legend", async () => {
    const six = await Dataset.fromRows(["Paris", "Lyon", "Marseille", "Bordeaux", "Toulouse", "Nice"].flatMap((city, i) => Array.from({ length: i + 2 }, () => ({ city, n: i }))));
    const o = optionOf(await Chart.create("categorical_bars", { dataset: six }, { columns: ["city"] }), { width: 330, height: 260 });
    expect((o.xAxis[0]!.axisLabel as { interval: number }).interval).toBe(0);
    const r = await new LogisticRegression().train("won", d, { features: { include: ["x", "z"] } });
    const roc = optionOf(await Chart.create("roc", { result: r }));
    const chance = roc.series.at(-1)!;
    expect(chance.itemStyle!.color).toBe(chance.lineStyle!.color);
  });

  it("values too close to 0 to be drawn: said when the chart is made", async () => {
    const tiny = await Dataset.fromRows(Array.from({ length: 20 }, (_, i) => ({ p: (i + 1) * 1e-300 })));
    await expect(Chart.create("histogram", { dataset: tiny }, { columns: ["p"] })).rejects.toThrow(/too close to 0.*multiply/);
  });
});
