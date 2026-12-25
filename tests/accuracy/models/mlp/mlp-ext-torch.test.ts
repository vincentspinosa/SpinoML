/**
 * MLP extensions (engines plan 6.3) vs PyTorch: activations (values and autograd derivatives),
 * NAdam / RAdam / Adamax, CrossEntropyLoss(weight, label_smoothing), PoissonNLLLoss, focal and
 * weighted BCE losses with gradients through a per-layer-activation network, warm restarts /
 * LinearLR / OneCycleLR, and torch.optim.LBFGS. Needs torch on PATH's python3 (owner Mac).
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "../../../../src/engine/memory";
import { seedPrng } from "../../../../src/engine/api";
import { MLP_ACT, MLP_OPT, MLP_SCHED } from "../../../../src/engine/mlp-api";
import { pyRef, py } from "../../py-ref";
import { recordNear } from "../../validation-record";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const r = rng(21);
const g = () => r() + r() + r() + r() - 2;
const N = 30;
const X = Array.from({ length: N }, () => [g() * 1.5, g(), r() * 2 - 1]);
const Xf = X.flat();
const YC = X.map((x) => Math.round(Math.exp(0.4 * x[0]! - 0.3 * x[1]! + 0.5) + r()));
const YB = X.map((x) => (x[0]! + 0.5 * x[1]! + 0.3 * g() > 0 ? 1 : 0));
const YM = X.map((x) => (x[0]! > 0.4 ? 2 : x[1]! > 0 ? 1 : 0));

const TORCH = py("models/mlp-ext-torch/01.py");

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("MLP extensions vs PyTorch", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });
  const f64 = (v: number[]) => {
    const p = alloc(ex, Math.max(v.length, 1) * 8);
    writeF64(ex, p, v);
    return p;
  };
  const i32 = (v: number[]) => {
    const p = alloc(ex, Math.max(v.length, 1) * 4);
    writeI32(ex, p, v);
    return p;
  };

  it("activations and derivatives = torch.nn.functional (autograd)", () => {
    const xs = [-25, -7.5, -3.2, -2.99, -1.3, -0.4, -1e-9, 0.2, 0.77, 1.9, 2.99, 3.01, 4.7, 19.9, 20.5, 33];
    const e = pyRef<{ v: number[][]; g: number[][] }>(TORCH + py("models/mlp-ext-torch/02.py"), { xs });
    const ov = alloc(ex, 8);
    const og = alloc(ex, 8);
    for (let k = 6; k <= 13; k++) {
      const vals: number[] = [];
      const grads: number[] = [];
      for (const x of xs) {
        ex.mlpActivation(k, x, 0.01, 1, ov, og);
        vals.push(readF64(ex, ov, 1)[0]!);
        grads.push(readF64(ex, og, 1)[0]!);
      }
      near(vals, e.v[k - 6]!, 1e-14, `act ${k}`);
      near(grads, e.g[k - 6]!, 1e-13, `d act ${k}`);
    }
  });

  it("NAdam / RAdam / Adamax = torch.optim", () => {
    const rr = rng(4);
    const theta = Array.from({ length: 5 }, () => rr() - 0.5);
    const grads = Array.from({ length: 15 }, () => Array.from({ length: 5 }, () => (rr() - 0.5) * 2));
    for (const [name, opt, wd] of [["NAdam", MLP_OPT.nadam, 0.01], ["RAdam", MLP_OPT.radam, 0.01], ["Adamax", MLP_OPT.adamax, 0.01]] as const) {
      const e = pyRef<number[]>(TORCH + py("models/mlp-ext-torch/03.py"), { theta, grads, name, wd });
      const P = f64(theta);
      const G = alloc(ex, 40);
      const M = f64(new Array(5).fill(0));
      const V = f64(new Array(5).fill(0));
      const S = f64(new Array(5).fill(0));
      const outT = alloc(ex, 4);
      let t = 0;
      for (const gr of grads) {
        writeF64(ex, G, gr);
        expect(ex.mlpOptimizerStep(opt, P, G, M, V, 5, 0.01, 0.9, 0.999, 1e-8, wd, 0, 0, 0, t, outT, S, 0, 0)).toBe(0);
        t = readI32(ex, outT, 1)[0]!;
      }
      near(Array.from(readF64(ex, P, 5)), e, 1e-13, name);
    }
  });

  it("losses with gradients through a per-layer network = torch autograd", () => {
    const cases = [
      { name: "poisson", widths: [3, 5, 4, 1], acts: [6, 9], task: 0, y: YC, loss: 3 },
      { name: "ce weight+smoothing", widths: [3, 5, 4, 3], acts: [8, 7], task: 2, y: YM, cw: [1, 2, 0.5], smooth: 0.2 },
      { name: "weighted bce smoothing", widths: [3, 5, 4, 1], acts: [11, 13], task: 1, y: YB, cw: [0.7, 2], smooth: 0.1 },
      { name: "binary focal", widths: [3, 5, 4, 1], acts: [10, 12], task: 1, y: YB, focal: 2 },
      { name: "multiclass focal", widths: [3, 5, 4, 3], acts: [6, 4], task: 2, y: YM, focal: 1.5 },
    ];
    const pf = (widths: number[], sd: number) => {
      const rr = rng(sd);
      let n = 0;
      for (let L = 0; L < widths.length - 1; L++) n += widths[L]! * widths[L + 1]! + widths[L + 1]!;
      return Array.from({ length: n }, () => (rr() - 0.5));
    };
    const e = pyRef<{ loss: number; grad: number[] }[]>(TORCH + py("models/mlp-ext-torch/04.py"), { X, cases: cases.map((c, i) => ({ ...c, params: pf(c.widths, 50 + i) })) });
    cases.forEach((c, i) => {
      const params = pf(c.widths, 50 + i);
      const nL = c.widths.length - 1;
      const maxW = Math.max(...c.widths);
      const G = alloc(ex, params.length * 8);
      let loss: number;
      try {
        ex.mlpSetLayerOptions(i32(c.acts), 0, c.acts.length, 0);
        ex.mlpSetTrainingOptions(0, c.cw ? f64(c.cw) : 0, c.cw?.length ?? 0, c.smooth ?? 0, c.focal !== undefined ? 1 : 0, c.focal ?? 2, 0.5, 0.004);
        loss = ex.mlpLossGrad(f64(Xf), f64(c.y), N, i32(c.widths), nL, 1, c.task, 0.01, 1, f64(params), G, alloc(ex, (3 * nL * maxW + 2 * maxW) * 8), c.loss ?? 0, 1, 0, 0);
      } finally {
        ex.mlpResetOptions();
      }
      expect(Math.abs(loss - e[i]!.loss), c.name).toBeLessThanOrEqual(1e-12);
      near(Array.from(readF64(ex, G, params.length)), e[i]!.grad, 1e-11, c.name);
    });
  });

  it("CosineAnnealingWarmRestarts / LinearLR / OneCycleLR (+ β1 cycling) = torch.optim.lr_scheduler", () => {
    const e = pyRef<{ wr: number[]; lin: number[]; oc: number[][] }>(TORCH + py("models/mlp-ext-torch/05.py"));
    try {
      ex.mlpSetScheduleOptions(0, 1 / 3, 2, 0.25, 20, 1e3, 1, 0.8, 0.95);
      near(Array.from({ length: 46 }, (_, ep) => ex.mlpScheduleLrExt(0.1, MLP_SCHED.cosine_restarts, ep, 3, 0.001)), e.wr, 1e-13, "warm restarts");
      near(Array.from({ length: 12 }, (_, ep) => ex.mlpScheduleLrExt(0.1, MLP_SCHED.linear, ep, 8, 0.2)), e.lin, 1e-13, "linear");
      const ol = alloc(ex, 8);
      const om = alloc(ex, 8);
      const got = Array.from({ length: 37 }, (_, s) => {
        ex.mlpOneCycle(s, 37, 0.05, ol, om);
        return [readF64(ex, ol, 1)[0]!, readF64(ex, om, 1)[0]!];
      });
      near(got.flat(), e.oc.flat(), 1e-13, "one-cycle");
    } finally {
      ex.mlpResetOptions();
    }
  });

  it("L-BFGS = torch.optim.LBFGS (line_search_fn=None)", () => {
    const widths = [3, 4, 1];
    const n = 21;
    const y = X.map((x) => Math.sin(x[0]!) + 0.5 * x[1]!);
    seedPrng(ex, 5n);
    const P = alloc(ex, n * 8);
    ex.mlpInitWeights(i32(widths), 2, P);
    const p0 = Array.from(readF64(ex, P, n));
    const e = pyRef<number[]>(TORCH + py("models/mlp-ext-torch/06.py"), { p0, w: widths, X, y });
    const H = 5;
    const work = alloc(ex, ((2 * H + 4) * n + 2 * H) * 8);
    expect(ex.mlpFitLbfgs(f64(Xf), f64(y), N, i32(widths), 2, MLP_ACT.tanh, 0, 0.01, 1, P, alloc(ex, n * 8), alloc(ex, (3 * 2 * 4 + 8) * 8), work, alloc(ex, 25 * 8), alloc(ex, 8), alloc(ex, 4), 25, H, 1, 1e-7, 1e-9, 0, 0, 1, 0, 0, 1)).toBe(0);
    near(Array.from(readF64(ex, P, n)), e, 1e-9, "lbfgs");
  });
});
