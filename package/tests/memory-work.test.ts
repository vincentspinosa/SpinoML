/** What a program does with its data, when its memory is nearly full: an error that it can catch, and never a stop. */
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { alloc } from "../../src/engine/memory";
import type { EngineExports } from "../../src/engine/types";
import { messageBytes } from "../../src/workers/message-size";
import { packer } from "../../src/workers/dataset-pack";
import { Dataset } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { computationTooLarge, isEngineFull, notEnoughMemory } from "../src/runtime/memory";
import { mixedCsv } from "./memory-files";
import { FILL_MEMORY, runProgram } from "./memory-program";

const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-memory-work-"));
const file = path.join(work, "sales.csv");
const broken = path.join(work, "broken.csv");
beforeAll(() => {
  const text = mixedCsv(40_000);
  fs.writeFileSync(file, text);
  fs.writeFileSync(broken, `${text}1,2,3,4,5,6,7,8,9,10,11,12,13\n`);
});
afterAll(() => fs.rmSync(work, { recursive: true, force: true, maxRetries: 5 }));

/** Every work on the data, in a program that leaves `left` MB free; then the same with all its memory. */
const works = (left: number) => runProgram<[Record<string, string>, Record<string, string>]>(file, `${FILL_MEMORY}
  await S.SpinoML.ready();
  const d = await S.Dataset.load(file);
  const some = d.rows({ start: 0, stop: 20000 });
  await fillMemory(${left});
  const WORKS = {
    rows: () => d.rows().length,
    csvText: () => d.toCsvText().length,
    csvFile: () => d.toCsv(${JSON.stringify(path.join(work, "out.csv"))}),
    profile: () => d.profile.summary.length,
    script: () => new S.DataScript().add("sort_rows", { columns: ["price"] }).run(d),
    split: () => new S.DataScript().add("split_train_test", { test: 0.3 }).run(d),
    fixData: () => S.fixData(d, null, { into: "new" }),
    needsFixing: () => S.Dataset.load(${JSON.stringify(broken)}),
    fromRows: () => S.Dataset.fromRows(some),
  };
  const all = async () => {
    const said = {};
    for (const [name, f] of Object.entries(WORKS)) {
      await rest(100);
      try { await f(); said[name] = "done"; } catch (e) { said[name] = (e instanceof S.MemoryLimitError ? "" : e.name + ": ") + e.message; }
    }
    return said;
  };
  const full = await all();
  await freeMemory();
  console.log(JSON.stringify([full, await all()]));`, ["--max-old-space-size=300"]);

describe("a program whose memory is nearly full", () => {
  it("every work on the data says what it needs, and works when the memory is free again", () => {
    const [full, free] = works(18);
    const sentence = (what: string, name = "sales.csv") => new RegExp(`^${what} '${name.replace(".", "\\.")}' requires about \\d+ MB of memory, exceeding the \\d+ MB available\\. (Start Node\\.js with more memory: node --max-old-space-size=\\d+ app\\.js|Use a computer with more memory, or split the file into smaller ones\\.)$`);
    expect(full.rows).toMatch(sentence("Giving the rows of the dataset"));
    expect(full.csvText).toMatch(sentence("Writing the dataset"));
    expect(full.csvFile).toMatch(sentence("Writing the dataset"));
    expect(full.profile).toMatch(sentence("The profile of the dataset"));
    expect(full.script).toMatch(sentence("The result of the computation on the dataset"));
    expect(full.split).toMatch(/^(The result of the computation on|Splitting) the dataset 'sales\.csv' requires about/);
    expect(full.fixData).toMatch(sentence("Repairing the dataset"));
    expect(full.needsFixing).toMatch(sentence("The dataset", "broken.csv"));
    expect(full.fromRows).toMatch(sentence("The dataset", "dataset.csv"));
    expect(new Set(Object.values(free))).toEqual(new Set(["done"]));
  }, 120_000);

  it.each([30, 55])("with %i MB free: done, or the error, and the program goes on", (left) => {
    const [full, free] = works(left);
    for (const [name, said] of Object.entries(full)) expect(said === "done" || / requires about \d/.test(said), `${name}: ${said}`).toBe(true);
    expect(new Set(Object.values(free))).toEqual(new Set(["done"]));
  }, 120_000);
});

describe("asked again and again without the room", () => {
  it("the program is never stopped, and the work is done once the memory is free", () => {
    const [refused, after] = runProgram<[number, string]>(file, `${FILL_MEMORY}
      const d = await S.Dataset.load(file);
      await S.SpinoML.ready();
      await fillMemory(22);
      let refused = 0;
      for (const t = performance.now(); performance.now() - t < 4000; ) {
        try { d.toCsvText(); } catch (e) { if (!(e instanceof S.MemoryLimitError)) throw e; refused++; }
      }
      await freeMemory();
      console.log(JSON.stringify([refused, d.toCsvText().length > 1e6 ? "done" : "nothing"]));`, ["--max-old-space-size=300"]);
    expect(refused).toBeGreaterThan(10);
    expect(after).toBe("done");
  }, 120_000);
});

describe("a computation that lacks memory in its thread", () => {
  it("the error says it, with the name of the data, and the next computation works", () => {
    const said = runProgram<{ script: string[]; forest: string[]; after: number }>(file, `
      S.SpinoML.configure({ workers: 1 });
      const d = await S.Dataset.load(file);
      const words = (e) => [e.name, e.code, e.message, String(e.details.dataset)];
      const many = new S.DataScript().add("polynomial_features", { columns: ["price", "size", "ratio", "user", "age"], degree: 4 });
      const script = await many.run(d).then(() => ["done"], words);
      // Thirty thousand trees without a limit of depth: more than the 4 GB of the engine.
      const forest = await new S.RandomForestClassifier({ nEstimators: 30000 }).train("paid", d, { features: { include: ["price", "size", "age"] } }).then(() => ["done"], words);
      const after = (await new S.LinearRegression().train("price", d, { features: { include: ["size", "age"] } })).summary.test.mae.mean;
      console.log(JSON.stringify({ script, forest, after }));`, ["--max-old-space-size=60"]);
    expect(said.script.slice(0, 2)).toEqual(["MemoryLimitError", "MEMORY_LIMIT"]);
    expect(said.script[2]).toMatch(/^The computation on the dataset 'sales\.csv' requires more than the 60 MB of memory available\. (Start Node\.js|Use a computer)/);
    expect(said.forest).toEqual(["MemoryLimitError", "MEMORY_LIMIT", "The computation on the dataset 'sales.csv' requires more memory than the engine of SpinoML can have (4.0 GB at most). Use fewer rows or columns, or a smaller model: a forest takes less memory with fewer trees, or with maxDepth, minSamplesLeaf or maxLeafNodes.", "sales.csv"]);
    expect(said.after).toBeGreaterThan(0);
  }, 120_000);

  it("the message of the engine is the one that is recognised", () => {
    const full = { allocBytes: () => 0 } as unknown as EngineExports;
    let message = "";
    try { alloc(full, 8); } catch (e) { message = (e as Error).message; }
    expect(isEngineFull(message)).toBe(true);
    expect([isEngineFull(null), isEngineFull("The column is missing")]).toEqual([false, false]);
  });
});

describe("the advice", () => {
  it("counts what the program uses already: never less memory than today", () => {
    vi.spyOn(process, "constrainedMemory").mockReturnValue(0);
    vi.spyOn(os, "totalmem").mockReturnValue(256 * 1024 ** 3);
    const asked = (e: Error) => Number(/--max-old-space-size=(\d+)/.exec(e.message)![1]);
    const limit = asked(computationTooLarge("a", null)) / 2; // Twice the limit of this program, in MB, rounded up.
    expect(asked(notEnoughMemory("a", 40e6, 5e6))).toBeGreaterThan(limit * 0.7);
    vi.restoreAllMocks();
  });
});

describe("the size of a message", () => {
  it("is never below what the dataset takes, nor several times more", async () => {
    const { ds } = stateOf(await Dataset.fromText(mixedCsv(20_000)));
    const perValue = messageBytes(packer()(ds)) / (20_000 * 10);
    expect(perValue).toBeGreaterThan(20);
    expect(perValue).toBeLessThan(60);
  });

  it("lists of numbers and texts, nested, repeated, empty", () => {
    expect(messageBytes(null)).toBe(0);
    expect(messageBytes([])).toBe(0);
    expect(messageBytes(Array.from({ length: 10_000 }, (_, i) => i / 3))).toBe(Math.ceil(240_000 * 1.3));
    const list = Array.from({ length: 1000 }, (_, i) => `text ${i}`);
    expect(messageBytes({ a: list, b: list })).toBeLessThan(messageBytes({ a: list, b: [...list] }));
  });
});
