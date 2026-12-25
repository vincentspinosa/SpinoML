/**
 * The training lifecycle (SDK Implementation, Step 9): the checkpoint cadence, progress / epoch /
 * log events, checkpoint files, pause and resume (the same trajectory, also from a file in another
 * process), resume_from's key check, cancel (cooperative and forced), and the §13 matrix.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { checkpointFileName, isPausable, trainingKey } from "../../../src/app-core/training";
import { chunkEnds } from "../../../src/core/progress";
import { parseCheckpoint, serializeCheckpoint } from "../../../src/engine/mlp-checkpoint";
import { t } from "../../../src/i18n/translate";
import { parseModelFile } from "../../../src/models/bundle";
import { getAlgorithm, listAlgorithms } from "../../../src/models/registry";
import { Dataset } from "../src/data/index";
import { Model, MLP, RandomForestClassifier, Ridge, TrainingResult, TrainingRun } from "../src/models/index";
import { CancelledError, CheckpointMismatchError, OptionError, UnsupportedFormatError, UnsupportedOperationError } from "../src/internal/errors";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

const dir = tmpDir("lifecycle");
let csvFile: string;
let d: Dataset;
const OPTS = { features: { include: ["x1", "x2"] }, protocol: { kind: "none" as const } };
const mlp = () => new MLP({ epochs: 400, hidden_layers: [32, 16] });
const child = path.join(repoRoot, "sdk/node/tests/lifecycle/child.mjs");
const state = (r: TrainingResult) => JSON.stringify({ state: r.model.toJSON().algorithmState, outputs: r.outputs });
let reference: string;

beforeAll(async () => {
  const lines = ["x1,x2,y,c"];
  for (let i = 0; i < 200; i++) lines.push([Math.sin(i), Math.cos(i * 0.3), Math.sin(i) * 2 + Math.cos(i * 0.3), i % 3 ? "a" : "b"].map((v) => (typeof v === "number" ? v.toFixed(4) : v)).join(","));
  csvFile = writeFile(dir, "data.csv", `${lines.join("\n")}\n`);
  d = await Dataset.load(csvFile);
  reference = state(await mlp().train("y", d, OPTS));
});
afterAll(() => SpinoML.close());

describe("A — the checkpoint cadence", () => {
  it("checkpoints at the 20 progress chunks and at every multiple of every_epochs; files only at the multiples", async () => {
    const out = path.join(dir, "cadence");
    const run = new MLP({ epochs: 50 }).train("y", d, { ...OPTS, checkpoint: { every_epochs: 7, directory: out } });
    const files: number[] = [];
    run.on("checkpoint", (c: { epoch: number }) => files.push(c.epoch));
    await run;
    expect(TrainingRun.boundariesOf(run)).toEqual(chunkEnds(50, 20, 7).filter((e) => e < 50));
    expect(files).toEqual([7, 14, 21, 28, 35, 42, 49]);
    expect(fs.readdirSync(out).filter((f) => f.endsWith(".json")).length).toBe(7);
    // The legacy automatic-download design is not used by the Train flow (only its format list is read).
    const uses = execFileSync("grep", ["-rl", "checkpoint-runner\\|checkpoint-schedule", path.join(repoRoot, "src")], { encoding: "utf8" }).trim().split("\n").map((f) => path.relative(repoRoot, f)).sort();
    expect(uses).toEqual(["src/training/checkpoint-runner.ts"]);
  });
});

describe("B — progress, epochs and the log", () => {
  it("progress is the engine's onProgress; epoch gives { epoch, epochs, loss }; log is No-Code's training log", async () => {
    const progress: Array<{ stage: string; done: number; total: number }> = [];
    const epochs: Array<{ epoch: number; epochs: number | null; loss: number }> = [];
    const log: string[] = [];
    const run = new MLP({ epochs: 60 }).train("y", d, OPTS);
    run.on("progress", (p: never) => progress.push(p)).on("epoch", (e: never) => epochs.push(e)).on("log", (m: string) => log.push(m));
    const r = await run;
    expect(progress.some((p) => p.stage === "model")).toBe(true);
    expect(progress.some((p) => p.stage === "fit")).toBe(true);
    expect(epochs.map((e) => e.epoch)).toEqual(chunkEnds(60, 20, 0));
    expect(epochs.every((e) => e.epochs === 60)).toBe(true);
    expect(epochs[epochs.length - 1]!.loss).toBe(r.history!.loss[59]);
    const res = TrainingResult.resultOf(r);
    expect(log).toEqual([t("tp.fitted", { algo: "mlp", rows: res.final.nTrainRows }), ...res.warnings, ...res.checks.map((c) => c.message)]);
  });
});

describe("C — checkpoints, pause and resume", () => {
  it("checkpoint files: complete JSON with the training's key and No-Code's file name", async () => {
    const out = path.join(dir, "files");
    const run = mlp().train("y", d, { ...OPTS, checkpoint: { every_epochs: 100, directory: out } });
    await run;
    const files = fs.readdirSync(out).sort();
    expect(files.length).toBe(3);
    const p = TrainingResult.preparedOf(await run);
    for (const f of files) {
      const cp = parseCheckpoint(fs.readFileSync(path.join(out, f), "utf8"));
      expect(cp.key).toBe(trainingKey(p.input, p.config));
      expect(cp.label).toBe("Neural network (MLP) on data.csv");
      expect(f).toBe(checkpointFileName(cp));
    }
    // One name for all: the last one stays.
    const one = path.join(dir, "one");
    await mlp().train("y", d, { ...OPTS, checkpoint: { every_epochs: 100, directory: one, file_name: "latest.json" } });
    expect(fs.readdirSync(one)).toEqual(["latest.json"]);
    expect(parseCheckpoint(fs.readFileSync(path.join(one, "latest.json"), "utf8")).partial!.state.epoch).toBe(300);
  });

  it("a process killed while writing leaves only complete checkpoint files", async () => {
    const out = path.join(dir, "killed");
    const p = spawn(process.execPath, [child, csvFile, path.join(dir, "never.json"), "--checkpoints", out], { cwd: path.join(repoRoot, "sdk/node"), stdio: "ignore" });
    await new Promise<void>((res) => {
      const iv = setInterval(() => {
        if (fs.existsSync(out) && fs.readdirSync(out).filter((f) => f.endsWith("_checkpoint.json")).length >= 5) {
          clearInterval(iv);
          res();
        }
      }, 20);
    });
    p.kill("SIGKILL");
    await new Promise((res) => p.on("exit", res));
    const files = fs.readdirSync(out).filter((f) => f.endsWith(".json"));
    expect(files.length).toBeGreaterThanOrEqual(5);
    for (const f of files) expect(() => parseCheckpoint(fs.readFileSync(path.join(out, f), "utf8")), f).not.toThrow();
  });

  it("pause → resume, and resume from the file in a new process, give the uninterrupted training exactly", async () => {
    const out = path.join(dir, "pause");
    const run = mlp().train("y", d, { ...OPTS, checkpoint: { directory: out } });
    await new Promise<void>((res) => run.on("epoch", () => res()));
    const info = await run.pause();
    expect(run.state).toBe("paused");
    expect(info!.path).toBe(path.join(out, fs.readdirSync(out)[0]!));
    // Only at a chunk boundary.
    expect(chunkEnds(400, 20, 0)).toContain(info!.epoch);
    expect(await run.pause()).toEqual(info);
    // From the file, in another process.
    const fromFile = path.join(dir, "from-file.json");
    execFileSync(process.execPath, [child, csvFile, fromFile, info!.path!], { cwd: path.join(repoRoot, "sdk/node") });
    expect(fs.readFileSync(fromFile, "utf8")).toBe(reference);
    // In this process.
    const events: string[] = [];
    run.on("resumed", () => events.push("resumed"));
    await run.resume();
    expect(run.state).toBe("running");
    const r = await run;
    expect(state(r)).toBe(reference);
    expect(events).toEqual(["resumed"]);
    // The final model is a standard model file.
    const f = await r.model.save(path.join(dir, "mlp-model.json"));
    expect((await parseModelFile(fs.readFileSync(f, "utf8"), "mlp-model.json")).kind).toBe("spinoml-model");
    await expect(run.resume()).rejects.toBeInstanceOf(OptionError);
  });

  it("resume_from: the same training only (No-Code's key check); a checkpoint object works too", async () => {
    const out = path.join(dir, "rf");
    await mlp().train("y", d, { ...OPTS, checkpoint: { every_epochs: 200, directory: out } });
    const file = path.join(out, fs.readdirSync(out)[0]!);
    expect(state(await mlp().train("y", d, { ...OPTS, resume_from: file }))).toBe(reference);
    const obj = JSON.parse(fs.readFileSync(file, "utf8"));
    expect(state(await mlp().train("y", d, { ...OPTS, resume_from: obj }))).toBe(reference);
    await expect(new MLP({ epochs: 400, hidden_layers: [32, 8] }).train("y", d, { ...OPTS, resume_from: file })).rejects.toBeInstanceOf(CheckpointMismatchError);
    await expect(mlp().train("y", d, { ...OPTS, seed: 3, resume_from: file })).rejects.toThrow(/belongs to another training/);
    const noKey = { ...parseCheckpoint(fs.readFileSync(file, "utf8")), key: undefined };
    await expect(mlp().train("y", d, { ...OPTS, resume_from: writeFile(dir, "nokey.json", serializeCheckpoint(noKey as never)) })).rejects.toThrow(/does not say which training/);
    await expect(mlp().train("y", d, { ...OPTS, resume_from: writeFile(dir, "junk.json", "{}") })).rejects.toBeInstanceOf(UnsupportedFormatError);
  });

  it("models that cannot pause: checkpoint, resume_from and pause are refused", async () => {
    await expect(new Ridge().train("y", d, { ...OPTS, checkpoint: { directory: dir } })).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(new MLP({ optimizer: "lbfgs" }).train("y", d, { ...OPTS, resume_from: "x.json" })).rejects.toThrow(/L-BFGS/);
    const run = new Ridge().train("y", d, OPTS);
    await expect(run.pause()).rejects.toBeInstanceOf(UnsupportedOperationError);
    await run;
    await expect(new MLP({ epochs: 10 }).train("y", d, { ...OPTS, checkpoint: { every_epochs: 2 } })).rejects.toThrow(/give "checkpoint.directory"/);
    // A pause asked for after the end is refused.
    const late = new MLP({ epochs: 2 }).train("y", d, OPTS);
    await late;
    await expect(late.pause()).rejects.toThrow(/completed/);
  });
});

describe("D — cancel", () => {
  it("cooperative: rejects with CancelledError, state cancelled (MLP and random forest); cancel discards, pause keeps", async () => {
    const run = mlp().train("y", d, OPTS);
    await new Promise<void>((res) => run.on("epoch", () => res()));
    await run.cancel();
    await expect(run).rejects.toBeInstanceOf(CancelledError);
    expect(run.state).toBe("cancelled");
    expect(run.checkpoint === null || run.checkpoint.path === null).toBe(true);
    const rf = new RandomForestClassifier({ n_estimators: 3000 }).train("c", d, { features: { include: ["x1", "x2"] } });
    await new Promise<void>((res) => rf.on("progress", (p: { stage: string }) => p.stage === "model" && res()));
    await rf.cancel();
    await expect(rf).rejects.toBeInstanceOf(CancelledError);
    // A paused training discarded: the run rejects, its checkpoint file stays.
    const out = path.join(dir, "discard");
    const paused = mlp().train("y", d, { ...OPTS, checkpoint: { directory: out } });
    await new Promise<void>((res) => paused.on("epoch", () => res()));
    const info = await paused.pause();
    await paused.cancel();
    await expect(paused).rejects.toBeInstanceOf(CancelledError);
    expect(fs.existsSync(info!.path!)).toBe(true);
  });

  it("forced: the worker is stopped and replaced; the next training runs", async () => {
    const before = workerPool().stats.started;
    const run = new MLP({ epochs: 100000 }).train("y", d, OPTS);
    await new Promise<void>((res) => run.on("epoch", () => res()));
    await run.cancel({ force: true });
    await expect(run).rejects.toBeInstanceOf(CancelledError);
    expect((await new Ridge().train("y", d, OPTS)).task).toBe("regression");
    expect(workerPool().stats.started).toBeGreaterThan(before);
  });
});

describe("E — the §13 matrix, per algorithm", () => {
  it("progress and cancel everywhere; checkpoints, pause and resume only where No-Code pauses", async () => {
    for (const a of listAlgorithms({ includeBaselines: true })) {
      const target = !a.needsTarget ? null : a.family === "regression" ? "y" : "c";
      const m = new Model(a.id);
      const pausable = isPausable(getAlgorithm(a.id), {});
      const opts = a.needsTarget ? { features: { include: ["x1", "x2"] } } : { features: { include: ["x1", "x2"] }, protocol: { kind: "none" as const } };
      expect(m.pausable, a.id).toBe(pausable);
      let progress = 0;
      const run = m.train(target, d, opts);
      run.on("progress", () => progress++);
      expect(run.pausable, a.id).toBe(pausable);
      if (!pausable) {
        await expect(run.pause(), a.id).rejects.toBeInstanceOf(UnsupportedOperationError);
        await expect(m.train(target, d, { ...opts, checkpoint: { directory: dir } }), a.id).rejects.toBeInstanceOf(UnsupportedOperationError);
      }
      await run;
      expect(progress, a.id).toBeGreaterThan(0);
      const c = m.train(target, d, opts);
      await c.cancel();
      await expect(c, a.id).rejects.toBeInstanceOf(CancelledError);
    }
  }, 300_000);
});
