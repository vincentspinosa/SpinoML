/**
 * Forecasting from past values, down to the prediction of the next day, and the memory of long work:
 * a search with many candidates uses the memory of one, what is computed many times uses that of one time, and
 * the engine's own tables never reach the data.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { Chart } from "../src/charts/index";
import { Dataset, DataScript, exportProfile, type Row } from "../src/data/index";
import { compareModels, LinearRegression, LogisticRegression, predictMany, RandomForestClassifier, type TrainingResult } from "../src/models/index";
import { loadEngine } from "../src/runtime/engine";
import { SpinoML, workerPool } from "../src/runtime/spinoml";

afterAll(() => SpinoML.close());

describe("forecasting from past values", () => {
  const days: Row[] = Array.from({ length: 60 }, (_, i) => ({
    day: new Date(Date.UTC(2026, 0, 1 + i)).toISOString().slice(0, 10),
    sales: Math.round((100 + 0.5 * i + 12 * Math.sin(i * 0.9) + (7 * ((i * 37) % 11)) / 11) * 1000) / 1000,
  }));
  const next = { day: "2026-03-02", sales: null };
  const script = () => {
    const s = new DataScript("past").add("sort_rows", { columns: ["day"] });
    for (const periods of [1, 2, 3]) s.add("lag", { columns: ["sales"], periods });
    return s.add("drop_rows_missing", { columns: ["sales_lag3"] });
  };
  let dataset: Dataset;
  let result: TrainingResult;
  beforeAll(async () => {
    dataset = await Dataset.fromRows(days, { roles: { day: "time" } });
    result = await new LinearRegression().train("sales", dataset, { script: script(), protocol: { kind: "temporal", test: 0.2, timeColumn: "day" } });
  });

  it("the script makes every feature: a date and a quantity are enough, and the test reads the days before it", () => {
    expect([...result.features].sort()).toEqual(["sales_lag1", "sales_lag2", "sales_lag3"]);
    expect(result.outputs.find((o) => o.name === "test")!.rowIndexes.length).toBe(12);
    // numpy.linalg.lstsq on the 45 first rows that have 3 past values, measured on the 12 last ones.
    expect(result.summary.test!.mae!.mean).toBeCloseTo(7.178183614425173, 8);
  });

  it("the next day: the last days and the new row, of which only the last one is asked", async () => {
    const rows = [...days.slice(-3), next];
    for (const selection of [{ start: -1 }, [3], [-1]]) {
      const output = await result.model.predict(rows, selection);
      expect(output.rowIndexes).toEqual([3]);
      expect(output.predictions).toHaveLength(1);
      expect(output.predictions[0] as number).toBeCloseTo(125.25715089143748, 8);
    }
    const whole = await result.model.predict(await Dataset.fromRows([...days, next], { roles: { day: "time" } }), { start: -1 });
    expect(whole.predictions[0] as number).toBeCloseTo(125.25715089143748, 8);
  });

  it("a day without its past is refused, and the message names its row", async () => {
    await expect(result.model.predict([...days.slice(-3), next], [1, 3])).rejects.toThrow(/row 1 has no value for “sales_lag3”/);
    await expect(result.model.predict([next])).rejects.toThrow(/row 0 has no value/);
  });

  it("a script that leaves no feature is refused", async () => {
    await expect(new LinearRegression().train("sales", dataset, { script: new DataScript("x").add("sort_rows", { columns: ["day"] }) })).rejects.toThrow(/No feature column/);
    await expect(new LinearRegression().train("sales", dataset)).rejects.toThrow(/at least one feature column/);
  });

  it("steps that learn nothing do not warn that they learned from every row; the others do", async () => {
    const learned = /learned from every row/;
    const trainOn = async (d: Dataset) => (await new LinearRegression().train("sales", d, { protocol: { kind: "temporal", test: 0.2, timeColumn: "day" } })).warnings.join("\n");
    const past = (await script().run(dataset)) as Dataset;
    expect(await trainOn(past)).not.toMatch(learned);
    const holes = await Dataset.fromRows(days.map((d, i) => ({ ...d, promo: i % 5 ? i % 3 : null })), { roles: { day: "time" } });
    const filled = async (o: object) => (await new DataScript("s").add("impute_simple", { columns: ["promo"], ...o }).run(holes)) as Dataset;
    expect(await trainOn(await filled({ strategy: "constant", fillValue: "0" }))).not.toMatch(learned);
    expect(await trainOn(await filled({ strategy: "median" }))).toMatch(learned);
    expect(await trainOn((await new DataScript("s").add("scale_standard", { columns: ["sales_lag1"] }).run(past)) as Dataset)).toMatch(learned);
  });
});

describe("the memory of long work", () => {
  const rows: Row[] = Array.from({ length: 900 }, (_, i) => ({ a: (i * 7919) % 101, b: (i * 104729) % 97, c: (i * 31) % 89, y: (((i * 7919) % 101) + ((i * 13) % 40) > 70 ? "in" : "out") }));
  let dataset: Dataset;
  /** The memory of the engines at the end of their jobs. */
  const seen: number[] = [];
  beforeAll(async () => {
    dataset = await Dataset.fromRows(rows);
    const pool = workerPool() as unknown as { finish: (...a: unknown[]) => unknown };
    const finish = pool.finish.bind(pool);
    pool.finish = (...a) => {
      if (typeof a[3] === "number") seen.push(a[3]);
      return finish(...a);
    };
  });
  const largest = async (work: () => Promise<unknown>) => {
    seen.length = 0;
    await work();
    expect(seen.length).toBeGreaterThan(0);
    return Math.max(...seen);
  };
  const search = (n: number) => new RandomForestClassifier({ seed: 1 }).search("y", dataset, { spaces: { nEstimators: Array.from({ length: n }, (_, i) => 60 + i) }, protocol: { kind: "kfold", nFolds: 3 } });

  it("a search of 12 candidates uses the memory of a search of 2", async () => {
    const two = await largest(async () => search(2));
    expect(await largest(async () => search(12))).toBeLessThan(two * 1.3);
  });

  it("30 folds use the memory of 3, and 40 shuffles of each column that of 2", async () => {
    const folds = (nRepeats: number, shuffles: number) => largest(async () => new RandomForestClassifier({ nEstimators: 60, seed: 1 }).train("y", dataset, { protocol: { kind: "repeated_kfold", nFolds: 3, nRepeats }, permutationImportance: { nRepeats: shuffles } }));
    const few = await folds(1, 2);
    expect(await folds(10, 2)).toBeLessThan(few * 1.3);
    expect(await folds(1, 40)).toBeLessThan(few * 1.3);
  });

  it("charts, comparisons, profiles and reports give their memory back", async () => {
    const memory = (await loadEngine()).memory;
    const [one, two] = [await new LogisticRegression().train("y", dataset), await new RandomForestClassifier({ nEstimators: 20 }).train("y", dataset)];
    const outputs = await predictMany([one.model, two.model], dataset);
    const work = async () => {
      await Chart.create("correlation_heatmap", { dataset }, { columns: ["a", "b", "c"] });
      await Chart.create("roc", { result: one });
      await Chart.create("histogram", { dataset }, { columns: ["a"] });
      await compareModels(outputs);
      exportProfile(dataset, "json");
      dataset.correlations("spearman");
      await one.toMarkdown();
    };
    await work();
    const before = memory.buffer.byteLength;
    const top = (await loadEngine()).heapMark();
    for (let i = 0; i < 5; i++) await work();
    expect((await loadEngine()).heapMark()).toBe(top);
    expect(memory.buffer.byteLength).toBe(before);
  });
});

describe("the engine's own memory", () => {
  it("no function of the engine allocates after the start: its tables would end up over the data", () => {
    // The stub runtime never frees. One allocation at each p-value once wrote over the results of the next ones.
    const wat = fs.readFileSync(path.resolve(import.meta.dirname, "../../build/spinoml-engine.wat"), "utf8");
    const bad: string[] = [];
    for (const f of wat.split(/\n (?=\(func )/).slice(1)) {
      const name = f.split(/\s+/)[1]!;
      if (name !== "$~start" && !name.startsWith("$~lib/") && /call \$~lib\/(rt|array|staticarray|string|typedarray)[^\n]*(__new|__alloc|__renew|#constructor|#slice|#concat|#map|#push)/.test(f)) bad.push(name);
    }
    expect(wat).toContain("$~lib/rt/stub/__new");
    expect(bad).toEqual([]);
  });

  it("the same computation gives the same numbers after thousands of others", async () => {
    const dataset = await Dataset.fromRows(Array.from({ length: 150 }, (_, i) => Object.fromEntries(Array.from({ length: 12 }, (_, j) => [`c${j}`, ((i * 7919 + j * 104729) % (101 + j * 7)) + ((i * 31 * (j + 1)) % 17) / 7]))));
    const engine = (await loadEngine()) as unknown as { __new(size: number, id: number): number };
    const at = engine.__new(8, 0);
    const first = dataset.correlations("spearman");
    for (let k = 0; k < 120; k++) expect(dataset.correlations("spearman")).toEqual(first);
    expect(engine.__new(8, 0) - at).toBeLessThan(64);
  });
});
