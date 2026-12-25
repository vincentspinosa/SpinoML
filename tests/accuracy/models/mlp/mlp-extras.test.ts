import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitMlp,
  predictMlp,
  MlpTrainController,
  capturePrng,
  restorePrng,
  FACTORY_MLP,
  splitValidationIndices,
} from "../../../../src/engine/mlp-api";
import { seedPrng, selectStream, nextF64 } from "../../../../src/engine/api";
import {
  basicTrainFields,
  isFieldVisible,
} from "../../../../src/training/param-view";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function toyRegression(n = 40): { X: number[]; y: number[] } {
  const X: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const x0 = i / (n - 1);
    X.push(x0);
    y.push(2 * x0);
  }
  return { X, y };
}

describe("M-10 dropout", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("factory dropout is 0", () => {
    expect(FACTORY_MLP.dropout).toBe(0);
  });

  it("trains with dropout p>0 using mlp_dropout stream; predict has no dropout", () => {
    const { X, y } = toyRegression(48);
    const fit = fitMlp(ex, X, y, 1, "regression", {
      hiddenLayers: [8, 4],
      epochs: 40,
      batchSize: 8,
      learningRate: 0.05,
      dropout: 0.2,
      shuffle: true,
      seed: 0n,
    });
    expect(fit.dropout).toBe(0.2);
    expect(fit.finalLoss).toBeLessThan(1);
    const a = predictMlp(ex, [0.5], fit).predictions[0]!;
    const b = predictMlp(ex, [0.5], fit).predictions[0]!;
    // Inference is deterministic (dropout off)
    expect(a).toBe(b);
  });
});

describe("M-12 early stopping", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("factory early stopping off", () => {
    expect(FACTORY_MLP.earlyStopping).toBe(false);
    expect(FACTORY_MLP.patience).toBe(5);
    expect(FACTORY_MLP.minImprovement).toBe(0);
  });

  it("stops early and restores best weights (val from train fraction, seed 0)", () => {
    const { X, y } = toyRegression(60);
    const fit = fitMlp(ex, X, y, 1, "regression", {
      hiddenLayers: [16, 8],
      epochs: 80,
      batchSize: 8,
      learningRate: 0.05,
      earlyStopping: true,
      patience: 3,
      validationFraction: 0.2,
      minImprovement: 0,
      seed: 0n,
    });
    expect(fit.earlyStoppedEpoch).not.toBeNull();
    expect(fit.earlyStoppedEpoch!).toBeLessThan(80);
    expect(fit.history.length).toBe(fit.earlyStoppedEpoch!);
  });
});

describe("early stopping holdout and best-weight restore (Audit 2)", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("holdout is a seeded random permutation; stratified for classes", () => {
    const n = 100;
    const a = splitValidationIndices(ex, n, 0.2, 0n);
    const b = splitValidationIndices(ex, n, 0.2, 0n);
    const c = splitValidationIndices(ex, n, 0.2, 1n);
    expect(a.valIdx.length).toBe(20);
    expect(a.valIdx).toEqual(b.valIdx);
    expect(a.valIdx).not.toEqual(c.valIdx);
    // Not the former evenly spaced pattern.
    const gaps = new Set(a.valIdx.slice(1).map((v, i) => v - a.valIdx[i]!));
    expect(gaps.size).toBeGreaterThan(1);
    expect([...a.trainIdx, ...a.valIdx].sort((x, y) => x - y)).toEqual(
      Array.from({ length: n }, (_, i) => i),
    );
    // 80 / 20 classes → exactly 16 / 4 in the holdout.
    const y = Array.from({ length: n }, (_, i) => (i < 80 ? 0 : 1));
    const s = splitValidationIndices(ex, n, 0.2, 3n, y);
    expect(s.valIdx.filter((i) => y[i] === 0).length).toBe(16);
    expect(s.valIdx.filter((i) => y[i] === 1).length).toBe(4);
  });

  it("restores the best-validation weights when the epoch budget runs out", () => {
    const { X, y } = toyRegression(40);
    const Xval = [0.05, 0.33, 0.61, 0.9];
    const yval = Xval.map((v) => 2 * v + 0.3); // offset: val loss is not monotone
    const base = {
      hiddenLayers: [8],
      batchSize: 8,
      learningRate: 0.2,
      earlyStopping: true,
      patience: 1000, // never reached: the budget ends training
      minImprovement: 0,
      seed: 0n,
      Xval,
      yval,
    };
    const E = 12;
    const valMse = (fit: ReturnType<typeof fitMlp>) => {
      const p = predictMlp(ex, Xval, fit).predictions;
      return p.reduce((acc, v, i) => acc + (v - yval[i]!) ** 2, 0) / p.length;
    };
    // Same seed → same trajectory: the k-epoch fit is the model after epoch k.
    const perEpoch = Array.from({ length: E }, (_, k) =>
      valMse(fitMlp(ex, X, y, 1, "regression", { ...base, epochs: k + 1 })),
    );
    // Meaningful only if the best epoch is not the last one.
    expect(perEpoch.indexOf(Math.min(...perEpoch))).toBeLessThan(E - 1);
    const final = fitMlp(ex, X, y, 1, "regression", { ...base, epochs: E });
    expect(valMse(final)).toBeCloseTo(Math.min(...perEpoch), 12);
  });
});

describe("F-50 pause/resume", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("prngSetState restores sequence", () => {
    seedPrng(ex, 7n);
    selectStream(ex, "mlp_dropout");
    const a = nextF64(ex);
    const snap = capturePrng(ex);
    const b = nextF64(ex);
    restorePrng(ex, snap);
    const b2 = nextF64(ex);
    expect(b2).toBe(b);
    void a;
  });

  it("pause finishes batch and resume continues", () => {
    const { X, y } = toyRegression(32);
    const ctrl = new MlpTrainController();
    // First run a bit then pause on next batch
    const run1 = ctrl.run(ex, X, y, 1, "regression", {
      hiddenLayers: [4],
      epochs: 5,
      batchSize: 4,
      learningRate: 0.05,
      seed: 1n,
    });
    // Without pause request, completes
    expect(run1.status).toBe("completed");
    expect(run1.fit).not.toBeNull();

    const ctrl2 = new MlpTrainController();
    // Request pause before starting so first batch completes then pauses
    ctrl2.requestPause();
    const paused = ctrl2.run(ex, X, y, 1, "regression", {
      hiddenLayers: [4],
      epochs: 5,
      batchSize: 4,
      learningRate: 0.05,
      seed: 2n,
    });
    expect(paused.status).toBe("paused");
    expect(ctrl2.getCheckpoint()).not.toBeNull();
    const cp = ctrl2.getCheckpoint()!;
    expect(cp.params.length).toBeGreaterThan(0);
    expect(cp.prng.s0).toBeGreaterThanOrEqual(0n);

    const resumed = ctrl2.run(ex, X, y, 1, "regression", {
      hiddenLayers: [4],
      epochs: 5,
      batchSize: 4,
      learningRate: 0.05,
      seed: 2n,
    });
    expect(resumed.status).toBe("completed");
    expect(resumed.fit!.history.length).toBe(5);
  });
});

describe("F-49 Basic vs Full view", () => {
  it("Basic includes MLP fields the Train UI actually renders; verbose is Full-only", () => {
    const basic = basicTrainFields("mlp");
    expect(basic.has("epochs")).toBe(true);
    expect(basic.has("learningRate")).toBe(true);
    expect(basic.has("dropout")).toBe(true);
    expect(basic.has("earlyStopping")).toBe(true);
    // Unrendered constructor params (optimizer, hiddenLayers, …) stay out of Basic
    // so the UI does not imply they are selectable.
    expect(basic.has("optimizer")).toBe(false);
    expect(basic.has("hiddenLayers")).toBe(false);
    expect(isFieldVisible("mlp", "verbose", "basic")).toBe(false);
    expect(isFieldVisible("mlp", "verbose", "full")).toBe(true);
    expect(isFieldVisible("mlp", "epochs", "basic")).toBe(true);
    expect(isFieldVisible("mlp", "epochs", "full")).toBe(true);
  });
});
