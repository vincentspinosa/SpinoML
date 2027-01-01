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

describe("the memory that the data take", () => {
  it("a dataset keeps its typed columns, not the cells of the file", async () => {
    const perValue = measure<number>("const before = used(); const d = await S.Dataset.load(file); console.log((used() - before) / (d.nRows * d.nCols));");
    // 78 bytes with the cells.
    expect(perValue).toBeLessThan(55);
    const d = await Dataset.load(file);
    expect(stateOf(d).scanResult).toMatchObject({ separator: ",", headerPresent: true, rowCount: ROWS });
    expect(stateOf(d).scanResult).not.toHaveProperty("rows");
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
