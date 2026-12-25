/**
 * The `spinoml` command (SDK Implementation, Step 12): each command against the library call it
 * makes, Ctrl+C in `train` (pause → resume gives the uninterrupted model; twice: stop; cancel for
 * a model that cannot pause; --no-signals), exit codes, and no signal handler on import.
 */
import { afterAll, describe, expect, it } from "vitest";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { Data, Dataset } from "../src/data/index";
import { formatDataset } from "../src/data/print";
import { Model } from "../src/models/index";
import { SpinoML } from "../src/runtime/spinoml";
import { rowsOption } from "../src/cli/cli";
import { repoRoot } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

const bin = path.join(repoRoot, "sdk/node/dist/cli/main.js");
const tutorial = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");
const fixtures = path.join(repoRoot, "tests/fixtures/sdk");
const dir = tmpDir("cli");
afterAll(() => SpinoML.close());

function cli(args: string[], cwd = dir) {
  const r = spawnSync(process.execPath, [bin, ...args], { cwd, encoding: "utf8", timeout: 120_000 });
  return { code: r.status, out: r.stdout, err: r.stderr };
}

/** A training in a child process, interrupted with SIGINT once its first epochs are reported. */
function interrupted(args: string[], times: number, cwd = dir, afterMs: number | null = null): Promise<{ code: number | null; signal: string | null; out: string; err: string }> {
  return new Promise((resolve) => {
    const p = spawn(process.execPath, [bin, ...args], { cwd, stdio: ["ignore", "pipe", "pipe"] });
    let out = "";
    let err = "";
    let sent = 0;
    p.stdout.on("data", (b: Buffer) => (out += b.toString()));
    // A model without epochs: interrupt after a while.
    if (afterMs !== null) setTimeout(() => (sent++, p.kill("SIGINT")), afterMs);
    p.stderr.on("data", (b: Buffer) => {
      err += b.toString();
      if (sent === 0 && afterMs === null && /epoch \d+/.test(err)) {
        sent++;
        p.kill("SIGINT");
        if (times > 1) setTimeout(() => p.kill("SIGINT"), 30);
      }
    });
    p.on("exit", (code, signal) => resolve({ code, signal, out, err }));
  });
}

const csv = (() => {
  const lines = ["x1,x2,y"];
  for (let i = 0; i < 200; i++) lines.push([Math.sin(i), Math.cos(i * 0.3), Math.sin(i) * 2 + Math.cos(i * 0.3)].map((v) => v.toFixed(4)).join(","));
  return writeFile(dir, "mlp.csv", `${lines.join("\n")}\n`);
})();

describe("commands", () => {
  it("--version, --help, unknown commands and options (exit 1)", () => {
    expect(cli(["--version"]).out).toMatch(/^spinoml \d+\.\d+\.\d+ \(engine /);
    expect(cli(["--help"]).out).toContain("spinoml train <model_id> <target|-> <data>");
    expect(cli([]).code).toBe(1);
    const u = cli(["nope"]);
    expect([u.code, u.err]).toEqual([1, expect.stringContaining('unknown command "nope"')]);
    expect(cli(["print", tutorial, "--bogus", "1"]).err).toContain("Unknown option --bogus");
    expect(cli(["print"]).err).toContain("Missing argument");
  });

  it("print and profile: printDataset / printProfile; --save writes the profile", async () => {
    const r = cli(["print", tutorial, "--rows", "5", "--start", "10", "--step", "2", "--include", "radius_mean,diagnosis"]);
    expect(r.code).toBe(0);
    expect(r.out).toBe(`${formatDataset(await Dataset.load(tutorial), { nb_rows_to_print: 5, start_with_row: 10, step: 2, cols_to_include: ["radius_mean", "diagnosis"] })}\n`);
    const p = cli(["profile", tutorial, "--save", path.join(dir, "profile.json")]);
    expect(p.code).toBe(0);
    expect(p.out).toContain("radius_mean");
    expect(JSON.parse(fs.readFileSync(path.join(dir, "profile.json"), "utf8"))).toBeTruthy();
  });

  it("run: Data.run, its parts written as <stem>_<part>", async () => {
    const r = cli(["run", path.join(fixtures, "script.json"), tutorial, "-o", path.join(dir, "bc.csv")]);
    expect(r.code).toBe(0);
    expect(r.out).toContain("train: breast-cancer-dataset.csv — train: 455 rows");
    expect(fs.readFileSync(path.join(dir, "bc_train.csv"))).toEqual(fs.readFileSync(path.join(fixtures, "breast-cancer-dataset_train.csv")));
  });

  it("fix: fixData (problems, steps, the fixed file, the Fix script)", () => {
    const messy = writeFile(dir, "messy.csv", "a,a,b\n1,2,3\n4,5\n6,7,8,9\n");
    const r = cli(["fix", messy, "-o", path.join(dir, "fixed.csv"), "--save-script", path.join(dir, "fix.json")]);
    expect(r.code).toBe(0);
    expect(r.out).toContain("Problems found:");
    expect(fs.existsSync(path.join(dir, "fixed.csv"))).toBe(true);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "fix.json"), "utf8")).format).toBe("spinoml-fix-script");
    const again = cli(["fix", messy, "-o", path.join(dir, "fixed2.csv"), "--steps", path.join(dir, "fix.json")]);
    expect(again.code).toBe(0);
    expect(fs.readFileSync(path.join(dir, "fixed2.csv"))).toEqual(fs.readFileSync(path.join(dir, "fixed.csv")));
  });

  it("train, predict, chart: the model file, the predictions CSV, the chart file", async () => {
    const params = writeFile(dir, "params.json", JSON.stringify({ c: 0.5 }));
    const t = cli(["train", "logistic_regression", "diagnosis", tutorial, "--params", params, "-o", path.join(dir, "lr.json")]);
    expect(t.code).toBe(0);
    expect(t.out).toMatch(/logistic_regression \(binary\) on 455 training rows/);
    const lib = await new Model("logistic_regression", { c: 0.5 }).train("diagnosis", tutorial);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "lr.json"), "utf8")).algorithmState).toEqual(lib.model.toJSON().algorithmState);
    const p = cli(["predict", path.join(dir, "lr.json"), tutorial, "--rows", "0:50:2", "-o", path.join(dir, "pred.csv")]);
    expect(p.code).toBe(0);
    const o = await (await Model.load(path.join(dir, "lr.json"))).predict(tutorial, { start: 0, stop: 50, step: 2 });
    await o.saveCsv(path.join(dir, "pred-lib.csv"));
    expect(fs.readFileSync(path.join(dir, "pred.csv"), "utf8")).toBe(fs.readFileSync(path.join(dir, "pred-lib.csv"), "utf8"));
    expect(p.out).toMatch(/Metrics \(25 rows\): accuracy/);
    const c = cli(["chart", "roc", tutorial, "--model", path.join(dir, "lr.json"), "-o", path.join(dir, "roc.svg")]);
    expect([c.code, c.out]).toEqual([0, `ROC curve: ${path.join(dir, "roc.svg")}\n`]);
    const h = cli(["chart", "correlation_heatmap", tutorial, "--option", "method=spearman", "-o", path.join(dir, "corr.json")]);
    expect(h.code).toBe(0);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "corr.json"), "utf8")).options.method).toBe("spearman");
    expect(cli(["chart", "roc", tutorial]).err).toContain("-o is required");
    const k = cli(["train", "kmeans", "-", tutorial, "--exclude-features", "id,diagnosis", "--params", writeFile(dir, "k.json", JSON.stringify({ n_clusters: 3 }))]);
    expect([k.code, k.out]).toEqual([0, expect.stringContaining("kmeans (clustering)")]);
    void Data;
  });

  it("--rows: Python slices or indexes", () => {
    expect(rowsOption("0:50:2")).toEqual({ start: 0, stop: 50, step: 2 });
    expect(rowsOption("::-1")).toEqual({ step: -1 });
    expect(rowsOption("-5:")).toEqual({ start: -5 });
    expect(rowsOption("1,5,-1")).toEqual([1, 5, -1]);
    expect(rowsOption(undefined)).toBeNull();
    expect(() => rowsOption("a:b")).toThrow(/not a whole number/);
  });
});

describe("Ctrl+C in train (exit codes 2 and 3)", () => {
  const args = ["train", "mlp", "y", csv, "--params", writeFile(dir, "mlp.json", JSON.stringify({ epochs: 3000, hidden_layers: [64, 64] }))];

  it("once: pauses at the next checkpoint, prints where it is and how to resume (exit 3); resuming gives the uninterrupted model", async () => {
    const cwd = tmpDir("cli-pause");
    const small = ["train", "mlp", "y", csv, "--params", writeFile(cwd, "p.json", JSON.stringify({ epochs: 400, hidden_layers: [32, 16] })), "-o", "model.json"];
    const whole = cli(small, cwd);
    expect(whole.code).toBe(0);
    const reference = JSON.parse(fs.readFileSync(path.join(cwd, "model.json"), "utf8")).algorithmState;
    fs.rmSync(path.join(cwd, "model.json"));
    const r = await interrupted(small, 1, cwd);
    expect(r.code).toBe(3);
    const m = /Checkpoint: (.*)\nResume with: (.*)\n/.exec(r.out);
    expect(m).not.toBeNull();
    expect(fs.existsSync(m![1]!)).toBe(true);
    expect(m![2]).toContain("--resume");
    expect(fs.existsSync(path.join(cwd, "model.json"))).toBe(false);
    // The printed command, as a user would run it.
    const resumed = spawnSync("sh", ["-c", m![2]!.replace(/^spinoml /, `${JSON.stringify(process.execPath)} ${JSON.stringify(bin)} `)], { cwd, encoding: "utf8", timeout: 120_000 });
    expect(resumed.status, resumed.stderr).toBe(0);
    expect(JSON.parse(fs.readFileSync(path.join(cwd, "model.json"), "utf8")).algorithmState).toEqual(reference);
  });

  it("twice: stops at once (exit 2)", async () => {
    const r = await interrupted(args, 2);
    expect(r.code).toBe(2);
    expect(r.err).toContain("Stopping.");
  });

  it("a model that cannot pause is cancelled (exit 2); --no-signals leaves Ctrl+C to Node", async () => {
    const rf = await interrupted(["train", "random_forest_regressor", "y", csv, "--params", writeFile(dir, "rf.json", JSON.stringify({ n_estimators: 20000 }))], 1, dir, 1500);
    expect(rf.code).toBe(2);
    expect(rf.err).toContain("Cancelling…");
    const ns = await interrupted([...args, "--no-signals"], 1);
    expect(ns.signal).toBe("SIGINT");
  });
});

describe("the library", () => {
  it("installs no signal handler when imported", async () => {
    const before = process.listeners("SIGINT").length;
    const probe = writeFile(path.join(repoRoot, "sdk/node"), ".probe-signals.mjs", 'const n = process.listeners("SIGINT").length; await import("spinoml"); console.log(process.listeners("SIGINT").length - n);\n');
    try {
      const r = spawnSync(process.execPath, [probe], { cwd: path.join(repoRoot, "sdk/node"), encoding: "utf8" });
      expect(r.stdout.trim()).toBe("0");
    } finally {
      fs.rmSync(probe);
    }
    expect(process.listeners("SIGINT").length).toBe(before);
  });
});
