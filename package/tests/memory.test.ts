/**
 * The memory that the data take, measured in a program of its own on the built package. Each limit is between the
 * size before a gain of 1.0.2 and the size after it: a waste that comes back is found here.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Dataset, fixData } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { memoryFiles } from "./memory-files";

const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-memory-"));
const file = path.join(work, "mixed.csv");
const ROWS = 60_000;

beforeAll(() => {
  let s = 7;
  const r = () => (s = (s * 48271) % 2147483647) / 2147483647;
  const two = (v: number) => String(v).padStart(2, "0");
  const lines = ["price,size,ratio,gap,user,age,city,paid,day,score"];
  for (let i = 0; i < ROWS; i++) {
    lines.push([(r() * 1000).toFixed(3), (r() * 1000).toFixed(3), (r() * 1000).toFixed(3), r() < 0.1 ? "" : (r() * 1000).toFixed(3), Math.floor(r() * 9e8), Math.floor(r() * 90), ["Paris", "Lyon", "Marseille", "Saint-Etienne-du-Rouvray", "Brest"][Math.floor(r() * 5)], r() > 0.5 ? "yes" : "no", `202${Math.floor(r() * 5)}-${two(1 + Math.floor(r() * 12))}-${two(1 + Math.floor(r() * 28))}`, (r() * 1000).toFixed(3)].join(","));
  }
  fs.writeFileSync(file, `${lines.join("\n")}\n`);
});

afterAll(async () => {
  await SpinoML.close();
  fs.rmSync(work, { recursive: true, force: true, maxRetries: 5 });
});

/** Runs `code` in a new program, where `S` is the package and `used()` the memory in use. Returns what it prints, as JSON. */
function measure<T>(code: string, flags: string[] = []): T {
  const program = `
    const S = await import(${JSON.stringify(pathToFileURL(path.join(repoRoot, "package/dist/index.js")).href)});
    const file = ${JSON.stringify(file)};
    const used = () => { for (let i = 0; i < 4; i++) gc(); return process.memoryUsage().heapUsed; };
    ${code}
    process.exit(0);`;
  return JSON.parse(execFileSync(process.execPath, ["--expose-gc", ...flags, "--input-type=module", "-e", program], { encoding: "utf8", timeout: 120_000 })) as T;
}

/** The fingerprints that 1.0.1 gives to the files of memory-files.ts. */
const FINGERPRINTS = {
  "mixed.csv": "16bbaea980c205142ab84447d3b9c24aa17b00dab0b933c3f0acd52eb80362b6",
  "numbers.csv": "441bed25a76649a0a3c12f688eb64b87c772f00e35b8c623c37c8799e6e54727",
  "texts.csv": "b87dab182aee10d74d96a66a6d6a0bb41c6ecd2fdbc592b6cc591e32085e6b1e",
  "missing.csv": "f9984691a145ecc2198c35acef3818b60a6957a50acf910441c3be0eeb7e381c",
  "one-row.csv": "ff22fb80bcd78c88e6600b29b7e84aa7a2e2d84787930c0eadb145e4eed56f8c",
  "different.csv": "70d009d6420c782c3051c6127ea2b0684765a3a94f8260716a3b1168c49f2392",
};

describe("the same data as 1.0.1", () => {
  it("each file has the same fingerprint", async () => {
    const found: Record<string, string> = {};
    for (const [name, text] of Object.entries(memoryFiles())) found[name] = (await Dataset.fromText(text, { name })).fingerprint;
    expect(found).toEqual(FINGERPRINTS);
  });

  it("zero, minus zero, infinity and the longest whole numbers, which a fingerprint doesn't tell apart or a list could round", async () => {
    const [a, b, c, d] = stateOf(await Dataset.fromText(memoryFiles()["numbers.csv"]!)).ds.columns.map((x) => x.values);
    expect(a).toEqual([-0, 0, -0, 1.5]);
    expect(b).toEqual([0.5, -0, 0.1, Infinity]);
    expect(c).toEqual([9007199254740993n, 9007199254740992n, -9223372036854775808n, 9223372036854775807n]);
    expect(d).toEqual([1e308, -1e308, 5e-324, 0.30000000000000004]);
  });

  it("the columns without a missing value share one list, that nothing can change; the others have their own", async () => {
    const [a, b, c, d] = stateOf(await Dataset.fromText("a,b,c,d\n1,x,,\n2,y,3,\n")).ds.columns;
    expect(a!.valid).toBe(b!.valid);
    expect(a!.valid).toEqual([true, true]);
    expect(() => (a!.valid[0] = false)).toThrow(TypeError);
    expect([c!.valid, d!.valid]).toEqual([[false, true], [false, false]]);
  });
});

describe("the memory that the data take", () => {
  it("a dataset keeps its typed columns, not the cells of the file", async () => {
    const perValue = measure<number>("const before = used(); const d = await S.Dataset.load(file); console.log((used() - before) / (d.nRows * d.nCols));");
    // 79 bytes with 1.0.1; 45 without the cells; 26 with each value kept once.
    expect(perValue).toBeLessThan(35);
    const d = await Dataset.load(file);
    expect(stateOf(d).scanResult).toMatchObject({ separator: ",", headerPresent: true, rowCount: ROWS });
    expect(stateOf(d).scanResult).not.toHaveProperty("rows");
  }, 120_000);

  it("the result of a script keeps only what it changed", () => {
    const run = (step: string) => measure<number>(`const d = await S.Dataset.load(file); await S.SpinoML.ready(); const before = used(); const out = await new S.DataScript().add(${step}).run(d); console.log((used() - before) / (out.nRows * out.nCols));`);
    // 41 bytes with 1.0.1: each column came back as a copy.
    expect(run('"expression", { formula: "[price] * 2", name: "double" }')).toBeLessThan(12);
    // 44 bytes when the rows change: every column is new, but compact.
    expect(run('"filter_rows", { formula: "[price] >= 1" }')).toBeLessThan(38);
  }, 120_000);

  it("fixData still repairs a dataset from its cells as written: the same as from the file", async () => {
    const written = path.join(work, "written.csv");
    fs.writeFileSync(written, "name;price;day\n Ana ;1,50;03/01/2026\nBob;2,25;04/01/2026\nCid;;05/01/2026\n");
    const [fromDataset, fromFile] = [await fixData(await Dataset.load(written), null, { into: "new" }), await fixData(written, null, {})];
    expect(fromDataset.dataset.rows()).toEqual(fromFile.dataset.rows());
    expect(fromDataset.dataset.rows()[0]).toEqual({ name: "Ana", price: 1.5, day: "2026-01-03" });
    expect(fromDataset.fixScript.steps).toEqual(fromFile.fixScript.steps);
  });
});
