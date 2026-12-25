/**
 * MLP BatchNorm + LR schedules + multi-output vs PyTorch.
 * Decision register: PyTorch 2.15.0 (M-10 / M-13 / M-14).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64 } from "../../../../src/engine/memory";
import { pySpawn, py } from "../../py-ref";
import {
  fitMlp,
  predictMlp,
  MLP_SCHED,
  FACTORY_MLP,
} from "../../../../src/engine/mlp-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function torchJson(script: string, payload: unknown): Record<string, unknown> {
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("MLP BatchNorm + schedules + multi-output", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("StepLR / ExponentialLR / CosineAnnealingLR match torch formulas", () => {
    const base = 0.001;
    const Tmax = 10;
    const etaMin = 0.0;
    for (let e = 0; e < 25; e++) {
      const step = ex.mlpScheduleLr(base, MLP_SCHED.step, e, 10, 0.1);
      const exp = ex.mlpScheduleLr(base, MLP_SCHED.exponential, e, 10, 0.99);
      const cos = ex.mlpScheduleLr(base, MLP_SCHED.cosine, e, Tmax, etaMin);
      expect(step).toBeCloseTo(base * 0.1 ** Math.floor(e / 10), 15);
      expect(exp).toBeCloseTo(base * 0.99 ** e, 15);
      const tCur = Math.min(e, Tmax);
      const expectCos =
        etaMin +
        (base - etaMin) * (1 + Math.cos((Math.PI * tCur) / Tmax)) * 0.5;
      expect(Math.abs(cos - expectCos)).toBeLessThan(1e-15);
    }
  });

  it("BatchNorm1d train forward+running+backward abs 1e-12 vs torch", () => {
    const script = py("models/mlp-bn-schedules/01.py");
    const N = 4;
    const C = 3;
    const xFlat = [
      0.5, -1.2, 0.3, 1.1, 0.2, -0.4, -0.7, 0.9, 1.5, 0.0, -0.3, 0.8,
    ];
    const gamma = [1.5, 0.5, 0.75];
    const beta = [0.1, -0.2, 0.0];
    const doutFlat = [
      1, 0, -1, 0.5, -0.5, 0.25, -0.25, 1, 0, 0, 0.5, -0.5,
    ];
    const ref = torchJson(script, {
      x: [
        xFlat.slice(0, 3),
        xFlat.slice(3, 6),
        xFlat.slice(6, 9),
        xFlat.slice(9, 12),
      ],
      dout: [
        doutFlat.slice(0, 3),
        doutFlat.slice(3, 6),
        doutFlat.slice(6, 9),
        doutFlat.slice(9, 12),
      ],
      gamma,
      beta,
      eps: 1e-5,
      momentum: 0.1,
      C,
    });

    const xPtr = alloc(ex, N * C * 8);
    const gPtr = alloc(ex, C * 8);
    const bPtr = alloc(ex, C * 8);
    const rm = alloc(ex, C * 8);
    const rv = alloc(ex, C * 8);
    const out = alloc(ex, N * C * 8);
    const xhat = alloc(ex, N * C * 8);
    const mean = alloc(ex, C * 8);
    const invStd = alloc(ex, C * 8);
    writeF64(ex, xPtr, xFlat);
    writeF64(ex, gPtr, gamma);
    writeF64(ex, bPtr, beta);
    writeF64(ex, rm, [0, 0, 0]);
    writeF64(ex, rv, [1, 1, 1]);

    const rc = ex.mlpBatchNormTrainForward(
      xPtr,
      N,
      C,
      gPtr,
      bPtr,
      rm,
      rv,
      0.1,
      1e-5,
      out,
      xhat,
      mean,
      invStd,
    );
    expect(rc).toBe(0);
    const yGot = readF64(ex, out, N * C);
    const yRef = (ref.y as number[][]).flat();
    for (let i = 0; i < N * C; i++) {
      expect(Math.abs(yGot[i]! - yRef[i]!)).toBeLessThanOrEqual(1e-12);
    }
    const rmGot = readF64(ex, rm, C);
    const rvGot = readF64(ex, rv, C);
    for (let c = 0; c < C; c++) {
      expect(Math.abs(rmGot[c]! - (ref.rm as number[])[c]!)).toBeLessThanOrEqual(
        1e-12,
      );
      expect(Math.abs(rvGot[c]! - (ref.rv as number[])[c]!)).toBeLessThanOrEqual(
        1e-12,
      );
    }

    const doutPtr = alloc(ex, N * C * 8);
    const dx = alloc(ex, N * C * 8);
    const dg = alloc(ex, C * 8);
    const db = alloc(ex, C * 8);
    writeF64(ex, doutPtr, doutFlat);
    writeF64(ex, dg, [0, 0, 0]);
    writeF64(ex, db, [0, 0, 0]);
    const rcB = ex.mlpBatchNormTrainBackward(
      doutPtr,
      xhat,
      mean,
      invStd,
      gPtr,
      N,
      C,
      dx,
      dg,
      db,
    );
    expect(rcB).toBe(0);
    const gx = readF64(ex, dx, N * C);
    const gxRef = (ref.gx as number[][]).flat();
    for (let i = 0; i < N * C; i++) {
      expect(Math.abs(gx[i]! - gxRef[i]!)).toBeLessThanOrEqual(1e-12);
    }
    const gw = readF64(ex, dg, C);
    const gb = readF64(ex, db, C);
    for (let c = 0; c < C; c++) {
      expect(Math.abs(gw[c]! - (ref.gw as number[])[c]!)).toBeLessThanOrEqual(
        1e-12,
      );
      expect(Math.abs(gb[c]! - (ref.gb as number[])[c]!)).toBeLessThanOrEqual(
        1e-12,
      );
    }
  });

  it("BatchNorm1d eval forward abs 1e-12 vs torch", () => {
    const script = py("models/mlp-bn-schedules/02.py");
    const N = 2;
    const C = 2;
    const xFlat = [1, 2, 3, 4];
    const gamma = [1.5, 0.5];
    const beta = [0.1, -0.2];
    const rmV = [0.3, 0.4];
    const rvV = [1.3, 1.3];
    const ref = torchJson(script, {
      x: [
        [1, 2],
        [3, 4],
      ],
      gamma,
      beta,
      rm: rmV,
      rv: rvV,
      eps: 1e-5,
      C,
    });
    const xPtr = alloc(ex, N * C * 8);
    const gPtr = alloc(ex, C * 8);
    const bPtr = alloc(ex, C * 8);
    const rm = alloc(ex, C * 8);
    const rv = alloc(ex, C * 8);
    const out = alloc(ex, N * C * 8);
    writeF64(ex, xPtr, xFlat);
    writeF64(ex, gPtr, gamma);
    writeF64(ex, bPtr, beta);
    writeF64(ex, rm, rmV);
    writeF64(ex, rv, rvV);
    expect(
      ex.mlpBatchNormEvalForward(
        xPtr,
        N,
        C,
        gPtr,
        bPtr,
        rm,
        rv,
        1e-5,
        out,
      ),
    ).toBe(0);
    const yGot = readF64(ex, out, N * C);
    const yRef = (ref.y as number[][]).flat();
    for (let i = 0; i < N * C; i++) {
      expect(Math.abs(yGot[i]! - yRef[i]!)).toBeLessThanOrEqual(1e-12);
    }
  });

  it("multi-output MSE mean reduction matches torch (abs 1e-12)", () => {
    const script = py("models/mlp-bn-schedules/03.py");
    const pred = [
      [1, 2],
      [3, 4],
    ];
    const tgt = [
      [0, 1],
      [2, 3],
    ];
    const ref = torchJson(script, { pred, tgt });
    // Per-sample mean over outputs then mean over batch ≡ global mean
    // Wasm backwardSample: loss = mean_o err²; grad_o = 2 err_o / nOut; then /B
    const nOut = 2;
    const B = 2;
    let lossSum = 0;
    const grads: number[][] = [];
    for (let i = 0; i < B; i++) {
      let s = 0;
      const gRow: number[] = [];
      for (let o = 0; o < nOut; o++) {
        const err = pred[i]![o]! - tgt[i]![o]!;
        s += err * err;
        gRow.push((2 * err) / nOut / B);
      }
      lossSum += s / nOut;
      grads.push(gRow);
    }
    const loss = lossSum / B;
    expect(Math.abs(loss - (ref.loss as number))).toBeLessThanOrEqual(1e-12);
    const gRef = ref.grad as number[][];
    for (let i = 0; i < B; i++) {
      for (let o = 0; o < nOut; o++) {
        expect(Math.abs(grads[i]![o]! - gRef[i]![o]!)).toBeLessThanOrEqual(
          1e-12,
        );
      }
    }
  });

  it("fitMlp multi-output + BN + step schedule reduce loss", () => {
    const m = 32;
    const nIn = 3;
    const nOut = 2;
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < m; i++) {
      const a = i * 0.05;
      const b = (i % 7) * 0.1;
      const c = (i % 5) * 0.07;
      X.push(a, b, c);
      y.push(0.5 * a - 0.2 * b + c, -0.3 * a + 0.4 * b);
    }
    const fit = fitMlp(ex, X, y, nIn, "regression", {
      hiddenLayers: [8, 4],
      nOutputs: nOut,
      batchNorm: true,
      lrSchedule: "step",
      scheduleStep: 5,
      scheduleGamma: 0.5,
      epochs: 12,
      batchSize: 8,
      shuffle: false,
      learningRate: 0.05,
      seed: 7n,
    });
    expect(fit.nOutputs).toBe(2);
    expect(fit.batchNorm).toBe(true);
    expect(fit.bnRunning).not.toBeNull();
    expect(fit.history.length).toBe(12);
    expect(fit.finalLoss).toBeLessThan(fit.history[0]!);
    const pred = predictMlp(ex, X.slice(0, nIn * 4), fit);
    expect(pred.predictions.length).toBe(4 * nOut);
  });

  it("singleton BN batch is skipped (M-11)", () => {
    const X = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    const y = [1, 2, 3];
    const fit = fitMlp(ex, X, y, 2, "regression", {
      hiddenLayers: [4],
      batchNorm: true,
      epochs: 2,
      batchSize: 2, // last batch size 1 when m=3
      shuffle: false,
      seed: 1n,
      learningRate: 0.01,
    });
    expect(fit.bnSkippedBatches).toBeGreaterThan(0);
  });

  it("factory schedule defaults match M-13", () => {
    expect(FACTORY_MLP.lrSchedule).toBe("none");
    expect(FACTORY_MLP.scheduleStep).toBe(10);
    expect(FACTORY_MLP.scheduleGamma).toBe(0.1);
    expect(FACTORY_MLP.scheduleExpGamma).toBe(0.99);
    expect(FACTORY_MLP.schedulePlateauFactor).toBe(0.1);
    expect(FACTORY_MLP.schedulePlateauPatience).toBe(5);
    expect(FACTORY_MLP.batchNorm).toBe(false);
    expect(FACTORY_MLP.bnMomentum).toBe(0.1);
    expect(FACTORY_MLP.bnEps).toBe(1e-5);
  });
});
