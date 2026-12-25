/**
 * The documented examples (SDK Implementation §18.10 A–E, Step 7 D T5) run as written, against the
 * built package, importing "spinoml" by its own name as a user would.
 */
import { describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { repoRoot } from "./helpers";

const dir = path.join(repoRoot, "sdk/node/examples");
const run = (f: string) => execFileSync(process.execPath, [path.join(dir, f)], { cwd: path.join(repoRoot, "sdk/node"), encoding: "utf8", timeout: 120_000 });

describe("docs examples", () => {
  it("A. run a No-Code script", () => {
    const o = run("a-run-script.mjs");
    expect(o).toContain("[ 'train', 'test' ] 160 40");
    expect(o).toContain("dataset_processed_test.csv dataset_processed_train.csv");
  });
  it("B. load and inspect", () => {
    expect(run("b-load-inspect.mjs")).toMatch(/income/);
  });
  it("C. print", () => {
    const o = run("c-print.mjs");
    expect(o).toMatch(/C1100/); // row 100
    expect(o).toMatch(/C1145/); // row 145
  });
  it("D. direct preprocessing", () => {
    expect(run("d-direct-preprocessing.mjs").trim()).toBe("true true 5 id age income city_Lille city_Lyon city_Nice city_Paris age_x_income");
  });
  it("F. train with a script, without leakage, checkpoints, then predict", () => {
    expect(run("f-train.mjs").trim()).toBe("binary true 30 10 20\n50 computed 49 true");
  });
  it("E. several datasets", () => {
    expect(run("e-several-datasets.mjs").trim()).toBe("20 customer_id name city orders total jan.csv feb.csv feb.csv jan.csv");
  });
});
