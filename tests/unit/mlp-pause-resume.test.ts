/**
 * MLP pause / resume (engines plan F-50, MVP D10): continuing from a chunk-boundary checkpoint —
 * also after a round trip through the checkpoint file — gives exactly the same model as an
 * uninterrupted run; finished folds are replayed; a checkpoint of other data is refused.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { fitMlp, type MlpFitOptions } from "../../src/engine/mlp-api";
import { chunkEnds } from "../../src/core/progress";
import { createResumeSession, parseCheckpoint, serializeCheckpoint, type MlpChunkState, type TrainingCheckpoint } from "../../src/engine/mlp-checkpoint";
import { createDataset } from "../../src/dataset/canonical";
import type { ColumnData } from "../../src/dataset/types";
import { runExperiment } from "../../src/evaluation/protocol";
import "../../src/models/specs";
import "../../src/metrics/specs";
import "../../src/pipeline/ops";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
});

const n = 60;
const X = Array.from({ length: n * 2 }, (_, i) => Math.sin(i * 0.37) + (i % 7) * 0.1);
const yReg = Array.from({ length: n }, (_, i) => X[2 * i]! * 2 - X[2 * i + 1]! + 0.1 * Math.cos(i));
const yCls = yReg.map((v) => (v > 0 ? 1 : 0));

const CASES: Array<[string, "regression" | "binary", MlpFitOptions]> = [
  ["adam, shuffle, dropout, plateau schedule", "regression", { hiddenLayers: [6, 4], optimizer: "adam", epochs: 40, batchSize: 8, dropout: 0.2, lrSchedule: "plateau", schedulePlateauPatience: 2, seed: 7n }],
  ["sgd + momentum, batch norm, early stopping", "regression", { hiddenLayers: [5], optimizer: "sgd", momentum: 0.9, learningRate: 0.01, epochs: 40, batchSize: 10, batchNorm: true, earlyStopping: true, patience: 50, validationFraction: 0.2, seed: 3n }],
  ["nadam, one-cycle, classification", "binary", { hiddenLayers: [5], optimizer: "nadam", epochs: 40, batchSize: 12, lrSchedule: "one_cycle", seed: 11n, nClasses: 2 }],
];

describe("MLP pause / resume", () => {
  for (const [name, task, opts] of CASES) {
    it(`resumes exactly: ${name}`, () => {
      const y = task === "regression" ? yReg : yCls;
      const whole = fitMlp(ex, X, y, 2, task, { ...opts, progress: {} });
      const states: MlpChunkState[] = [];
      const again = fitMlp(ex, X, y, 2, task, { ...opts, onChunkState: (s) => states.push(s) });
      expect(again.params).toEqual(whole.params);
      expect(states.length).toBeGreaterThan(3);
      // Pause at a middle chunk, through the file format, then continue.
      const mid = states[Math.floor(states.length / 2)]!;
      const cp: TrainingCheckpoint = parseCheckpoint(serializeCheckpoint({ format: "spinoml-training-checkpoint", version: 1, finished: [], partial: { index: 0, state: mid } }));
      const resumed = fitMlp(ex, X, y, 2, task, { ...opts, resumeFrom: cp.partial!.state });
      expect(resumed.params).toEqual(whole.params);
      expect(resumed.history).toEqual(whole.history);
      expect(resumed.finalLoss).toBe(whole.finalLoss);
      expect(resumed.bnRunning).toEqual(whole.bnRunning);
      expect(resumed.earlyStoppedEpoch).toBe(whole.earlyStoppedEpoch);
      // Checkpoint files every 7 epochs: extra stops at exact epochs, same model, resumable from one of them.
      const every: MlpChunkState[] = [];
      const by7 = fitMlp(ex, X, y, 2, task, { ...opts, chunkEvery: 7, onChunkState: (s) => every.push(s) });
      expect(by7.params).toEqual(whole.params);
      expect(by7.history).toEqual(whole.history);
      const at = every.map((s) => s.epoch);
      for (const e of [7, 14, 21, 28, 35]) if (e < (whole.earlyStoppedEpoch ?? 40)) expect(at).toContain(e);
      const from14 = every.find((s) => s.epoch === 14)!;
      expect(fitMlp(ex, X, y, 2, task, { ...opts, resumeFrom: from14 }).params).toEqual(whole.params);
    });
  }

  it("chunk ends: the usual ~5 % boundaries plus every multiple of the checkpoint cadence", () => {
    expect(chunkEnds(40)).toEqual([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40]);
    expect(chunkEnds(10, 20, 3)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(chunkEnds(100, 20, 7).filter((e) => e % 7 === 0)).toEqual([7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98]);
    expect(chunkEnds(100, 20, 7).at(-1)).toBe(100);
  });

  it("refuses a checkpoint of other data", () => {
    const opts = CASES[0]![2];
    const states: MlpChunkState[] = [];
    fitMlp(ex, X, yReg, 2, "regression", { ...opts, onChunkState: (s) => states.push(s) });
    const y2 = yReg.map((v) => v + 1);
    expect(() => fitMlp(ex, X, y2, 2, "regression", { ...opts, resumeFrom: states[2]! })).toThrow(/does not match/);
  });

  it("k-fold experiment: finished folds replayed, the fold in progress continued, same results", async () => {
    const col = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
    const ds = await createDataset({ id: "d", rowCount: n, columns: [col("a", X.filter((_, i) => i % 2 === 0)), col("b", X.filter((_, i) => i % 2 === 1)), col("y", yReg)] });
    const input = { dataset: ds, roles: { a: "feature", b: "feature", y: "target" } };
    const config = { algorithmId: "mlp", params: { hiddenLayers: [4], epochs: 30, batchSize: 8, seed: 5 }, protocol: { kind: "kfold", nFolds: 3, seed: 2 } };
    const base = await runExperiment(ex, input as never, config as never);
    const cps: TrainingCheckpoint[] = [];
    const full = await runExperiment(ex, input as never, config as never, { resume: createResumeSession(null, (c) => cps.push(c)) });
    expect(full.summary).toEqual(base.summary);
    // A checkpoint in the middle of the second fold: one finished fit, one partial.
    const cp = cps.find((c) => c.partial?.index === 1 && c.partial.state.epoch >= 10)!;
    expect(cp.finished.map((f) => f.index)).toEqual([0]);
    const back = parseCheckpoint(serializeCheckpoint(cp));
    let trained = 0;
    const resumed = await runExperiment(ex, input as never, config as never, {
      resume: createResumeSession(back, () => trained++),
    });
    expect(resumed.summary).toEqual(base.summary);
    expect(resumed.oof).toEqual(base.oof);
    expect((resumed.final.state as { params: number[] }).params).toEqual((base.final.state as { params: number[] }).params);
    expect(trained).toBeGreaterThan(0);
  });
});
