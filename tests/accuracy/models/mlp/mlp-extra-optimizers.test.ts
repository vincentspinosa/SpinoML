/**
 * MLP AdamW / RMSprop / Adagrad / Adadelta vs PyTorch optimizer steps.
 * Decision register pins PyTorch 2.15.0; formulas verified on installed torch.
 * Adam / SGD paths remain covered by mlp.test.ts / mlp-extras.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64, readI32 } from "../../../../src/engine/memory";
import { pySpawn, py } from "../../py-ref";
import { fitMlp, MLP_OPT } from "../../../../src/engine/mlp-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function torchSteps(payload: Record<string, unknown>): {
  params: number[];
  torch: string;
} {
  const script = py("models/mlp-extra-optimizers/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

function wasmSteps(
  ex: EngineExports,
  opt: number,
  theta0: number[],
  grads: number[][],
  cfg: {
    lr: number;
    beta1: number;
    beta2: number;
    eps: number;
    weightDecay: number;
    momentum?: number;
    amsgrad?: boolean;
    rmsCentered?: boolean;
  },
): number[] {
  const n = theta0.length;
  const params = alloc(ex, n * 8);
  const grad = alloc(ex, n * 8);
  const mBuf = alloc(ex, n * 8);
  const vBuf = alloc(ex, n * 8);
  const sBuf = alloc(ex, n * 8);
  const outT = alloc(ex, 4);
  writeF64(ex, params, theta0);
  writeF64(ex, mBuf, new Array(n).fill(0));
  writeF64(ex, vBuf, new Array(n).fill(0));
  writeF64(ex, sBuf, new Array(n).fill(0));
  let adamT = 0;
  for (const g of grads) {
    writeF64(ex, grad, g);
    const rc = ex.mlpOptimizerStep(
      opt,
      params,
      grad,
      mBuf,
      vBuf,
      n,
      cfg.lr,
      cfg.beta1,
      cfg.beta2,
      cfg.eps,
      cfg.weightDecay,
      cfg.momentum ?? 0,
      0,
      0,
      adamT,
      outT,
      sBuf,
      cfg.amsgrad ? 1 : 0,
      cfg.rmsCentered ? 1 : 0,
    );
    if (rc !== 0) throw new Error(`mlpOptimizerStep rc=${rc}`);
    adamT = readI32(ex, outT, 1)[0]!;
  }
  return Array.from(readF64(ex, params, n));
}

describe("MLP extra optimizers (PyTorch parity)", () => {
  let ex: EngineExports;
  const theta0 = [0.5, -0.25, 1.0, 0.0];
  const grads = [
    [0.1, -0.2, 0.05, 0.3],
    [-0.05, 0.15, -0.1, 0.0],
    [0.2, 0.0, 0.25, -0.15],
  ];

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("AdamW steps match torch.optim.AdamW", () => {
    const cfg = {
      lr: 0.001,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
      weightDecay: 0.01,
    };
    const ours = wasmSteps(ex, MLP_OPT.adamw, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "AdamW",
      theta: theta0,
      grads,
      lr: cfg.lr,
      betas: [cfg.beta1, cfg.beta2],
      eps: cfg.eps,
      weight_decay: cfg.weightDecay,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("RMSprop steps match torch.optim.RMSprop", () => {
    const cfg = {
      lr: 0.01,
      beta1: 0.9,
      beta2: 0.99,
      eps: 1e-8,
      weightDecay: 0,
      momentum: 0,
    };
    const ours = wasmSteps(ex, MLP_OPT.rmsprop, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "RMSprop",
      theta: theta0,
      grads,
      lr: cfg.lr,
      alpha: cfg.beta2,
      eps: cfg.eps,
      weight_decay: 0,
      momentum: 0,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("Adagrad steps match torch.optim.Adagrad", () => {
    const cfg = {
      lr: 0.01,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-10,
      weightDecay: 0,
    };
    const ours = wasmSteps(ex, MLP_OPT.adagrad, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "Adagrad",
      theta: theta0,
      grads,
      lr: cfg.lr,
      eps: cfg.eps,
      weight_decay: 0,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("AdamW amsgrad matches torch.optim.AdamW(amsgrad=True)", () => {
    const cfg = {
      lr: 0.001,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
      weightDecay: 0.01,
      amsgrad: true,
    };
    const ours = wasmSteps(ex, MLP_OPT.adamw, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "AdamW",
      theta: theta0,
      grads,
      lr: cfg.lr,
      betas: [cfg.beta1, cfg.beta2],
      eps: cfg.eps,
      weight_decay: cfg.weightDecay,
      amsgrad: true,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("RMSprop centered matches torch.optim.RMSprop(centered=True)", () => {
    const cfg = {
      lr: 0.01,
      beta1: 0.9,
      beta2: 0.99,
      eps: 1e-8,
      weightDecay: 0,
      momentum: 0,
      rmsCentered: true,
    };
    const ours = wasmSteps(ex, MLP_OPT.rmsprop, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "RMSprop",
      theta: theta0,
      grads,
      lr: cfg.lr,
      alpha: cfg.beta2,
      eps: cfg.eps,
      weight_decay: 0,
      momentum: 0,
      centered: true,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("RMSprop centered+momentum matches torch", () => {
    const cfg = {
      lr: 0.01,
      beta1: 0.9,
      beta2: 0.99,
      eps: 1e-8,
      weightDecay: 0,
      momentum: 0.9,
      rmsCentered: true,
    };
    const ours = wasmSteps(ex, MLP_OPT.rmsprop, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "RMSprop",
      theta: theta0,
      grads,
      lr: cfg.lr,
      alpha: cfg.beta2,
      eps: cfg.eps,
      weight_decay: 0,
      momentum: 0.9,
      centered: true,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("Adagrad lr_decay≠0 matches torch.optim.Adagrad", () => {
    const lrDecay = 0.1;
    const cfg = {
      lr: 0.01,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-10,
      weightDecay: 0,
      momentum: lrDecay, // ABI: momentum slot = lr_decay for Adagrad
    };
    const ours = wasmSteps(ex, MLP_OPT.adagrad, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "Adagrad",
      theta: theta0,
      grads,
      lr: cfg.lr,
      eps: cfg.eps,
      weight_decay: 0,
      lr_decay: lrDecay,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("Adadelta steps match torch.optim.Adadelta", () => {
    const cfg = {
      lr: 1.0,
      beta1: 0.9,
      beta2: 0.9,
      eps: 1e-6,
      weightDecay: 0,
    };
    const ours = wasmSteps(ex, MLP_OPT.adadelta, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "Adadelta",
      theta: theta0,
      grads,
      lr: cfg.lr,
      rho: cfg.beta2,
      eps: cfg.eps,
      weight_decay: 0,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
  });

  it("Adam (L2-in-grad) still matches torch — regression guard", () => {
    const cfg = {
      lr: 0.001,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
      weightDecay: 0.01,
    };
    const ours = wasmSteps(ex, MLP_OPT.adam, theta0, grads, cfg);
    const ref = torchSteps({
      opt: "Adam",
      theta: theta0,
      grads,
      lr: cfg.lr,
      betas: [cfg.beta1, cfg.beta2],
      eps: cfg.eps,
      weight_decay: cfg.weightDecay,
    });
    for (let i = 0; i < theta0.length; i++) {
      expect(Math.abs(ours[i]! - ref.params[i]!)).toBeLessThan(1e-12);
    }
    // Decoupled AdamW must differ from Adam when wd≠0
    const adamw = wasmSteps(ex, MLP_OPT.adamw, theta0, grads, cfg);
    expect(
      adamw.some((v, i) => Math.abs(v - ours[i]!) > 1e-10),
    ).toBe(true);
  });

  it("fitMlp with each new optimizer reduces regression loss", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      X.push(x);
      y.push(2 * x + 0.1);
    }
    for (const optimizer of ["adamw", "rmsprop", "adagrad", "adadelta"] as const) {
      const fit = fitMlp(ex, X, y, 1, "regression", {
        optimizer,
        hiddenLayers: [8],
        epochs: 40,
        batchSize: 8,
        shuffle: false,
        seed: 0n,
      });
      expect(fit.history.length).toBe(40);
      expect(fit.finalLoss).toBeLessThan(fit.history[0]!);
    }
  });
});
