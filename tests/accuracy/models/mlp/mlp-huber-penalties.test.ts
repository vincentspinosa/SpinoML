/**
 * MLP Huber/MAE losses, L1/L2 weight penalties, grad-clip vs PyTorch.
 * Decision register: PyTorch 2.15.0 (M-07/M-10).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64, writeI32 } from "../../../../src/engine/memory";
import { pySpawn, py } from "../../py-ref";
import { fitMlp, MLP_LOSS } from "../../../../src/engine/mlp-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function torchLoss(payload: Record<string, unknown>): {
  loss: number[];
  grad: number[];
} {
  const script = py("models/mlp-huber-penalties/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

function torchClip(g: number[], maxNorm: number): number[] {
  const script = py("models/mlp-huber-penalties/02.py");
  const r = pySpawn(script, {
    input: JSON.stringify({ g, max_norm: maxNorm }),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout).g;
}

describe("MLP Huber/MAE + L1/L2 + grad-clip", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Huber/MAE/MSE loss+dpred match torch", () => {
    const pred = [-2, -0.5, 0, 0.5, 2, 1.5];
    const tgt = [0, 0, 0, 0, 0, 0.5];
    const cases: { kind: "mse" | "mae" | "huber"; id: number; delta: number }[] =
      [
        { kind: "mse", id: MLP_LOSS.mse, delta: 1 },
        { kind: "mae", id: MLP_LOSS.mae, delta: 1 },
        { kind: "huber", id: MLP_LOSS.huber, delta: 1 },
      ];
    for (const c of cases) {
      const ref = torchLoss({ pred, tgt, kind: c.kind, delta: c.delta });
      for (let i = 0; i < pred.length; i++) {
        const outL = alloc(ex, 8);
        const outG = alloc(ex, 8);
        const rc = ex.mlpRegressionLossGrad(
          pred[i]!,
          tgt[i]!,
          c.id,
          c.delta,
          outL,
          outG,
        );
        expect(rc).toBe(0);
        expect(Math.abs(readF64(ex, outL, 1)[0]! - ref.loss[i]!)).toBeLessThan(
          1e-12,
        );
        expect(Math.abs(readF64(ex, outG, 1)[0]! - ref.grad[i]!)).toBeLessThan(
          1e-12,
        );
      }
    }
  });

  it("clip_grad_norm matches torch", () => {
    const g0 = [3, 4, 0, -12];
    const maxNorm = 1.0;
    const grad = alloc(ex, g0.length * 8);
    writeF64(ex, grad, g0);
    expect(ex.mlpClipGradNorm(grad, g0.length, maxNorm)).toBe(0);
    const ours = Array.from(readF64(ex, grad, g0.length));
    const ref = torchClip(g0, maxNorm);
    for (let i = 0; i < g0.length; i++) {
      expect(Math.abs(ours[i]! - ref[i]!)).toBeLessThan(1e-12);
    }
  });

  it("L1/L2 penalties hit weights not biases", () => {
    // widths [2, 3, 1]: W0 3×2 + b0 3 + W1 1×3 + b1 1
    const widths = [2, 3, 1];
    const nLayers = 2;
    const nParams = 3 * 2 + 3 + 1 * 3 + 1;
    const params = new Array(nParams).fill(0);
    // set some weights and biases
    params[0] = 2; // W0
    params[1] = -1;
    params[6] = 5; // bias0 should be ignored by penalty
    params[9] = 0.5; // W1
    params[12] = 7; // bias1 ignored
    const wPtr = alloc(ex, widths.length * 4);
    writeI32(ex, wPtr, widths);
    const pPtr = alloc(ex, nParams * 8);
    writeF64(ex, pPtr, params);
    const gPtr = alloc(ex, nParams * 8);
    writeF64(ex, gPtr, new Array(nParams).fill(0));
    const outPen = alloc(ex, 8);
    const l1 = 0.1;
    const l2 = 0.2;
    expect(
      ex.mlpWeightPenalties(pPtr, gPtr, wPtr, nLayers, l1, l2, 1, outPen),
    ).toBe(0);
    // expected pen: l1*(|2|+|−1|+|0.5|) + l2*(4+1+0.25) = 0.1*3.5 + 0.2*5.25
    const expectedPen = l1 * 3.5 + l2 * 5.25;
    expect(Math.abs(readF64(ex, outPen, 1)[0]! - expectedPen)).toBeLessThan(
      1e-12,
    );
    const g = Array.from(readF64(ex, gPtr, nParams));
    // bias slots 6,7,8 and 12 must stay 0
    expect(g[6]).toBe(0);
    expect(g[7]).toBe(0);
    expect(g[8]).toBe(0);
    expect(g[12]).toBe(0);
    // ∂/∂w0 = l1*sign(2) + 2*l2*2 = 0.1 + 0.8 = 0.9
    expect(Math.abs(g[0]! - (l1 + 2 * l2 * 2))).toBeLessThan(1e-12);
    expect(Math.abs(g[1]! - (-l1 + 2 * l2 * -1))).toBeLessThan(1e-12);
  });

  it("fitMlp MAE and Huber reduce loss; gradClip runs", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      const x = i / 29;
      X.push(x);
      y.push(3 * x - 0.5 + ((i % 5) - 2) * 0.2);
    }
    for (const loss of ["mae", "huber"] as const) {
      const fit = fitMlp(ex, X, y, 1, "regression", {
        loss,
        huberDelta: 1.0,
        hiddenLayers: [8],
        epochs: 30,
        batchSize: 6,
        shuffle: false,
        seed: 0n,
        l2Penalty: 1e-4,
        gradClip: true,
        gradClipMaxNorm: 1.0,
      });
      expect(fit.finalLoss).toBeLessThan(fit.history[0]!);
    }
  });
});
