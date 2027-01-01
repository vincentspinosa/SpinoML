/** Tables with many rows: a function call takes about 120,000 values at most, and some tables of the engine were far larger than what they held. */
import { beforeAll, describe, expect, it } from "vitest";
import { fitRandomForest } from "../../src/engine/cart-api";
import { fitLogistic } from "../../src/engine/logistic-api";
import { alloc } from "../../src/engine/memory";
import { adjustedRandIndex } from "../../src/engine/metrics-unsup-api";
import type { EngineExports } from "../../src/engine/types";
import { optionCsv } from "../../src/workflow/charts";
import { Dataset, describeDataset, fixData, formatDataset } from "../src/data/index";
import { MemoryLimitError } from "../src/internal/errors";
import { KMeans, LogisticRegression, Model, RandomForestClassifier, type TrainingResult } from "../src/models/index";
import { writeText } from "../src/runtime/memory";
import fs from "node:fs";
import path from "node:path";
import { tmpDir } from "./data-helpers";
import { runProgram } from "./memory-program";
import { unitTestEngine } from "./helpers";

const ROWS = 150_000;
const dir = tmpDir("many-rows");
let seed = 5;
const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const lines = Array.from({ length: ROWS }, (_, i) => `${i % 89},${i % 7 ? (i % 1000) / 8 : ""}`);
let ex: EngineExports;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
});

describe("more rows than a function call can take", () => {
  it("a clean table is repaired", async () => {
    const data = await Dataset.fromText(`age,score\n${lines.join("\n")}\n`, { name: "clean.csv" });
    const fixed = await fixData(data, null, { into: "new" });
    expect([fixed.ok, fixed.dataset!.nRows]).toEqual([true, ROWS]);
  }, 120_000);

  it("a table that needs fixing is loaded, described, printed and repaired", async () => {
    const data = await Dataset.fromText(`age,score\n${lines.join("\n")}\n1,2,3,4\n`, { name: "broken.csv" });
    expect(data.needsFixing).toBeTruthy();
    expect(await describeDataset(data)).toMatchObject({ rows: ROWS + 1, cols: 4 });
    expect(formatDataset(data, { rows: ROWS + 1 }).split("\n").length).toBeGreaterThan(ROWS);
    expect((await fixData(data, null, { into: "new" })).ok).toBe(true);
  }, 120_000);

  it("a chart with as many points gives its values as CSV", () => {
    const csv = optionCsv({ series: [{ type: "scatter", data: lines.map((_, i) => [i, i % 7]) }] });
    expect(csv.trimEnd().split("\n").length).toBe(ROWS + 1);
  });

  it("a logistic regression with as many coefficients", () => {
    const [classes, features, rows] = [50, 2600, 100];
    const X = Array.from({ length: rows * features }, random);
    const fit = fitLogistic(ex, X, Array.from({ length: rows }, (_, i) => i % classes), features, classes, { maxIter: 1 });
    expect(fit.coef.length).toBe(classes * features);
    expect(fit.coef.every(Number.isFinite)).toBe(true);
  }, 60_000);
});

describe("the memory of the engine follows what is computed", () => {
  const n = 10_000;
  const X = Array.from({ length: n * 4 }, random);
  const y = Array.from({ length: n }, (_, i) => (X[4 * i]! + X[4 * i + 1]! + random() > 1.5 ? 1 : 0));
  /** What `f` takes from a new engine, in MB. */
  const takes = async (f: (ex: EngineExports) => unknown): Promise<number> => {
    const engine = (await unitTestEngine()).ex;
    f(engine);
    return engine.memory.buffer.byteLength / 1024 ** 2;
  };
  const forest = (options: object) => (e: EngineExports) => fitRandomForest(e, X, y, 4, { task: "classifier", nClasses: 2, nEstimators: 100, seed: 3n, ...options });

  it("a forest takes the room of its nodes, not of all those it could have", async () => {
    expect(await takes(forest({}))).toBeLessThan(45); // 130 MB before.
    for (const few of [{ maxDepth: 5 }, { minSamplesLeaf: 100 }, { maxLeafNodes: 40 }]) expect(await takes(forest(few)), JSON.stringify(few)).toBeLessThan(6);
  }, 120_000);

  it("the trees are the same, whatever the room that they had", () => {
    const all = forest({})(ex);
    const first = forest({ nEstimators: 7 })(ex);
    expect(first.nodeCount).toBeGreaterThan(7 * 500);
    expect(all.treeRoots.slice(0, 7)).toEqual(first.treeRoots);
    for (const [list, width] of [["nodes", 4], ["classProbs", 2], ["impurities", 1], ["nodeWeights", 1]] as const) {
      // The bits: the first number of a leaf is a NaN that holds two whole numbers.
      const bits = (values: ArrayLike<number>) => Buffer.from(Float64Array.from(values).buffer);
      expect(bits(all[list]!.slice(0, width * first.nodeCount)).equals(bits(first[list]!)), list).toBe(true);
    }
  }, 120_000);

  it("the clusters compared with a known answer: any number of rows", async () => {
    const found = Array.from({ length: 60_000 }, (_, i) => i % 3);
    expect(await takes((e) => expect(adjustedRandIndex(e, found, found.map((c) => 2 - c))).toBe(1))).toBeLessThan(4); // Refused, or 14 GB, before.
    const data = await Dataset.fromText(`a,b,kind\n${found.map((c) => `${c * 10 + random()},${random()},${"xyz"[c]}`).join("\n")}\n`);
    const r = await new KMeans({ nClusters: 3 }).train("kind", data);
    expect(r.summary.train!.ari!.mean).toBe(1);
  }, 120_000);

  it("the metrics and the steps of a training give their memory back", () => {
    const said = runProgram<Record<string, number>>("", `
      const wt = (await import("node:worker_threads")).default;
      const { syncBuiltinESMExports } = await import("node:module");
      let bytes = 0;
      const Base = wt.Worker;
      wt.Worker = class extends Base { constructor(...a) { super(...a); this.on("message", (m) => { if (m?.memoryBytes) bytes = m.memoryBytes; }); } };
      syncBuiltinESMExports();
      S.SpinoML.configure({ workers: 1 });
      const d = await S.Dataset.fromText("a,b,c,price,paid\\n" + Array.from({ length: 100000 }, (_, i) => [i % 97, i % 89, i % 7, (i * 31) % 1009, i % 2 ? "yes" : "no"].join(",")).join("\\n"));
      const said = {};
      for (const [M, target] of [["LogisticRegression", "paid"], ["LinearRegression", "price"]]) {
        await new S[M]().train(target, d, { features: { include: ["a", "b", "c"] } });
        said[M] = bytes / 1024 ** 2;
      }
      console.log(JSON.stringify(said));`);
    expect(said.LogisticRegression).toBeLessThan(15);
    expect(said.LinearRegression).toBeLessThan(30); // 100 MB before.
  }, 120_000);

  it("a size that 32 bits can't hold is refused", () => {
    for (const bytes of [2 ** 31, 2 ** 32 + 64, 1e12]) expect(() => alloc(ex, bytes), String(bytes)).toThrow(/growth refused/);
  });
});

describe("a model that is saved", () => {
  const trained = async (options: object): Promise<TrainingResult> => {
    const data = await Dataset.fromText(`a,b,paid\n${Array.from({ length: 6000 }, () => `${random()},${random()},${random() > 0.5 ? "yes" : "no"}`).join("\n")}\n`);
    return new RandomForestClassifier(options).train("paid", data);
  };

  it("a large one is written without spaces, and read again", async () => {
    const { model } = await trained({ nEstimators: 20 });
    const text = fs.readFileSync(await model.save(path.join(dir, "large")), "utf8");
    expect(text.length).toBeGreaterThan(1_000_000);
    expect(text.split("\n").length).toBe(2);
    const row = { a: 0.2, b: 0.7 };
    expect((await (await Model.load(path.join(dir, "large.json"))).predict(row)).proba).toEqual((await model.predict(row)).proba);
  }, 60_000);

  it("a small one keeps one value per line", async () => {
    const data = await Dataset.fromText(`a,paid\n${Array.from({ length: 40 }, (_, i) => `${i % 13},${i % 3 ? "yes" : "no"}`).join("\n")}\n`);
    const { model } = await new LogisticRegression().train("paid", data);
    const text = fs.readFileSync(await model.save(path.join(dir, "small")), "utf8");
    expect(text.split("\n").length).toBeGreaterThan(50);
  });

  it("longer than a text can be: the error says what to do", () => {
    const advice = "Train it with fewer trees.";
    const e = (() => {
      try {
        return writeText("This model", null, advice, () => "x".repeat(600_000_000)); // Refused by Node.js at once.
      } catch (error) {
        return error;
      }
    })() as MemoryLimitError;
    expect(e).toBeInstanceOf(MemoryLimitError);
    expect(e.message).toBe(`This model is too large for a file: Node.js can't hold a text of more than 512 MB. ${advice}`);
    expect(e.details).toEqual({ requiredBytes: 536_870_888, availableBytes: 536_870_888 });
    expect(() => writeText("x", "d", "", () => JSON.stringify(1n))).toThrow(TypeError);
  });
});
