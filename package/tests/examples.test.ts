/**
 * The documented examples run as written, against the
 * built package, importing "spinoml" by its own name as a user would.
 */
import { describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { repoRoot } from "./helpers";

const dir = path.join(repoRoot, "package/examples");
const run = (f: string) => execFileSync(process.execPath, [path.join(dir, f)], { cwd: path.join(repoRoot, "package"), encoding: "utf8", timeout: 120_000 });

/** Runs in a new folder inside the package, so that "spinoml" is this package. */
function inFolder(use: (folder: string) => void): void {
  const folder = fs.mkdtempSync(path.join(repoRoot, "package/.example-"));
  try {
    use(folder);
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
}

describe("docs examples", () => {
  it("A. run a script file", () => {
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
  it("the landing page's example: it runs as shown, prints what the page shows, and is the one of both READMEs", () => {
    const code = fs.readFileSync(path.join(repoRoot, "examples/landing.mjs"), "utf8");
    const { lines } = JSON.parse(fs.readFileSync(path.join(repoRoot, "examples/landing.output.json"), "utf8")) as { lines: string[] };
    inFolder((folder) => {
      fs.writeFileSync(path.join(folder, "landing.mjs"), code);
      expect(execFileSync(process.execPath, ["landing.mjs"], { cwd: folder, encoding: "utf8", timeout: 120_000 }).trim().split("\n")).toEqual(lines);
    });
    for (const f of ["README.md", "package/README.md"]) expect(fs.readFileSync(path.join(repoRoot, f), "utf8"), f).toContain(code.trim());
    expect(fs.readFileSync(path.join(repoRoot, "README.md"), "utf8")).toContain(lines.join("\n"));
  });

  it("the package's README: every example runs, in the order of the page", () => {
    const readme = fs.readFileSync(path.join(repoRoot, "package/README.md"), "utf8");
    const blocks = [...readme.matchAll(/```js\n([\s\S]*?)```/g)].map((m) => m[1]!);
    expect(blocks.length).toBeGreaterThanOrEqual(7);
    inFolder((folder) => {
      const row = (i: number) => [18 + ((i * 7) % 60), ["Paris", "Lyon", "Nice"][i % 3], 20000 + ((i * 1733) % 50000)];
      const table = (n: number, target: boolean) => [`age,city,income${target ? ",churned" : ""}`, ...Array.from({ length: n }, (_, i) => [...row(i), ...(target ? [(i * 7) % 60 > 25 ? "yes" : "no"] : [])].join(","))].join("\n");
      fs.writeFileSync(path.join(folder, "customers.csv"), `${table(120, true)}\n`);
      blocks.forEach((code, i) => {
        fs.writeFileSync(path.join(folder, `block-${i}.mjs`), code);
        execFileSync(process.execPath, [`block-${i}.mjs`], { cwd: folder, encoding: "utf8", timeout: 120_000 });
      });
      for (const f of ["churn_model.json", "income.svg"]) expect(fs.existsSync(path.join(folder, f)), f).toBe(true);
    });
  });
});
