/**
 * MLP extensions (engines plan 6.3) without PyTorch: activations vs SciPy/NumPy, losses vs NumPy
 * and finite differences, NAdam / RAdam / Adamax / schedules vs the PyTorch formulas re-written in
 * Python, initialisations, L-BFGS vs the torch.optim.LBFGS algorithm, per-layer settings at predict.
 * Exact torch parity: mlp-ext-torch.test.ts (needs torch).
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "../../../../src/engine/memory";
import { seedPrng } from "../../../../src/engine/api";
import { fitMlp, predictMlp, MLP_ACT, MLP_OPT, MLP_SCHED, MLP_INIT, MLP_LOSS, type MlpHiddenAct } from "../../../../src/engine/mlp-api";
import { getAlgorithm } from "../../../../src/models/registry";
import "../../../../src/models/register-implemented";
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
const r = rng(7);
const g = () => r() + r() + r() + r() - 2;
const N = 40;
const X = Array.from({ length: N }, () => [g() * 1.5, g(), r() * 2 - 1]);
const Xf = X.flat();
const YC = X.map((x) => Math.round(Math.exp(0.4 * x[0]! - 0.3 * x[1]! + 0.5) + r())); // counts
const YR2 = X.flat().slice(0, 2 * N).map((v, i) => Math.abs(v) + (i % 3)); // 2 outputs, ≥ 0
const YB = X.map((x) => (x[0]! + 0.5 * x[1]! + 0.3 * g() > 0 ? 1 : 0));
const YM = X.map((x) => (x[0]! > 0.4 ? 2 : x[1]! > 0 ? 1 : 0));

const PYHEAD = py("models/mlp-ext/01.py");

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("MLP extensions (6.3)", () => {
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

  it("activations: erf, values and derivatives (GELU, SELU, SiLU, Mish, Softplus, Hardswish, Hardtanh, Softsign)", () => {
    const xs = [-25, -7.5, -3.2, -3, -2.99, -1.3, -0.4, -1e-9, 0.2, 0.77, 1.9, 2.99, 3.01, 4.7, 19.9, 20.5, 33];
    const e = pyRef<{ erf: number[]; acts: number[][] }>(PYHEAD + py("models/mlp-ext/02.py"), { xs, ex: [-6, -4.2, -3.0000001, -2.9999999, -1.1, -0.3, 1e-8, 0.5, 2.2, 2.9999, 3.0001, 5.5] });
    const exs = [-6, -4.2, -3.0000001, -2.9999999, -1.1, -0.3, 1e-8, 0.5, 2.2, 2.9999, 3.0001, 5.5];
    exs.forEach((x, i) => expect(Math.abs(ex.mlpErf(x) - e.erf[i]!)).toBeLessThanOrEqual(1e-15 * Math.max(1e-3, Math.abs(e.erf[i]!))));
    const ov = alloc(ex, 8);
    const og = alloc(ex, 8);
    const val = (k: number, x: number) => {
      expect(ex.mlpActivation(k, x, 0.01, 1, ov, og)).toBe(0);
      return [readF64(ex, ov, 1)[0]!, readF64(ex, og, 1)[0]!] as const;
    };
    for (let k = 6; k <= 13; k++) {
      xs.forEach((x, i) => {
        const [v, gr] = val(k, x);
        const ref = e.acts[k - 6]![i]!;
        expect(Math.abs(v - ref), `act ${k} at ${x}: ${v} vs ${ref}`).toBeLessThanOrEqual(1e-15 * Math.max(1, Math.abs(ref)));
        // derivative vs central differences (away from the SELU / hardswish / hardtanh kinks)
        if (((k === 7 || k === 13) && Math.abs(x) < 1e-3) || (k === 11 && Math.abs(Math.abs(x) - 3) < 0.05) || (k === 12 && Math.abs(Math.abs(x) - 1) < 0.05)) return;
        const h = 1e-6 * Math.max(1, Math.abs(x));
        const fd = (val(k, x + h)[0] - val(k, x - h)[0]) / (2 * h);
        expect(Math.abs(gr - fd), `d act ${k} at ${x}: ${gr} vs ${fd}`).toBeLessThanOrEqual(2e-7 * Math.max(1, Math.abs(fd)));
      });
    }
  });

  /** Full-batch loss + gradient with per-layer activations and training options. */
  function lossGrad(cfg: { widths: number[]; acts: number[]; task: number; y: number[]; params: number[]; loss?: number; cw?: number[]; smooth?: number; focal?: number; quantile?: number; l1?: number; l2?: number }) {
    const nL = cfg.widths.length - 1;
    const maxW = Math.max(...cfg.widths);
    const m = X.length;
    try {
      expect(ex.mlpSetLayerOptions(i32(cfg.acts), 0, cfg.acts.length, 0)).toBe(0);
      expect(ex.mlpSetTrainingOptions(0, cfg.cw ? f64(cfg.cw) : 0, cfg.cw?.length ?? 0, cfg.smooth ?? 0, cfg.focal !== undefined ? 1 : 0, cfg.focal ?? 2, cfg.quantile ?? 0.5, 0.004)).toBe(0);
      const grad = alloc(ex, cfg.params.length * 8);
      const run = (p: number[]) => ex.mlpLossGrad(f64(Xf), f64(cfg.y), m, i32(cfg.widths), nL, 1, cfg.task, 0.01, 1, f64(p), grad, alloc(ex, (3 * nL * maxW + 2 * maxW) * 8), cfg.loss ?? 0, 1, cfg.l1 ?? 0, cfg.l2 ?? 0);
      const loss = run(cfg.params);
      const gr = Array.from(readF64(ex, grad, cfg.params.length));
      const fd = cfg.params.map((v, j) => {
        const h = 1e-6;
        const a = cfg.params.slice();
        const b = cfg.params.slice();
        a[j] = v + h;
        b[j] = v - h;
        return (run(a) - run(b)) / (2 * h);
      });
      return { loss, gr, fd };
    } finally {
      ex.mlpResetOptions();
    }
  }
  const paramsFor = (widths: number[], seedN: number) => {
    const rr = rng(seedN);
    let n = 0;
    for (let L = 0; L < widths.length - 1; L++) n += widths[L]! * widths[L + 1]! + widths[L + 1]!;
    return Array.from({ length: n }, () => (rr() - 0.5) * 1.4);
  };

  it("losses (Poisson, pinball, log-cosh, class-weighted / smoothed / focal CE) = NumPy; gradients = finite differences", () => {
    const cases: { name: string; widths: number[]; acts: number[]; task: number; y: number[]; loss?: number; cw?: number[]; smooth?: number; focal?: number; quantile?: number; l1?: number; l2?: number }[] = [
      { name: "poisson", widths: [3, 5, 4, 1], acts: [6, 9], task: 0, y: YC, loss: 3 },
      { name: "pinball", widths: [3, 5, 4, 2], acts: [7, 8], task: 0, y: YR2, loss: 4, quantile: 0.3 },
      { name: "logcosh", widths: [3, 5, 4, 2], acts: [10, 13], task: 0, y: YR2, loss: 5, l1: 0.01, l2: 0.02 },
      { name: "bce weights+smoothing", widths: [3, 5, 4, 1], acts: [11, 12], task: 1, y: YB, cw: [0.7, 2], smooth: 0.1 },
      { name: "binary focal", widths: [3, 5, 4, 1], acts: [6, 7], task: 1, y: YB, cw: [1.5, 0.5], focal: 2 },
      { name: "ce weights+smoothing", widths: [3, 5, 4, 3], acts: [8, 9], task: 2, y: YM, cw: [1, 2, 0.5], smooth: 0.2 },
      { name: "ce weights", widths: [3, 5, 4, 3], acts: [1, 4], task: 2, y: YM, cw: [1, 2, 0.5] },
      { name: "multiclass focal", widths: [3, 5, 4, 3], acts: [6, 13], task: 2, y: YM, focal: 1.5 },
    ];
    const e = pyRef<number[]>(PYHEAD + py("models/mlp-ext/03.py"), { X, cases: cases.map((c, i) => ({ ...c, params: paramsFor(c.widths, 100 + i) })) });
    cases.forEach((c, i) => {
      const res = lossGrad({ ...c, params: paramsFor(c.widths, 100 + i) });
      expect(Math.abs(res.loss - e[i]!), `${c.name} loss ${res.loss} vs ${e[i]}`).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(e[i]!)));
      const scale = Math.max(1, ...res.fd.map(Math.abs));
      res.gr.forEach((v, j) => expect(Math.abs(v - res.fd[j]!), `${c.name} grad[${j}] ${v} vs ${res.fd[j]}`).toBeLessThanOrEqual(2e-6 * scale));
    });
  });

  it("NAdam / RAdam / Adamax steps = the PyTorch update rules (NumPy)", () => {
    const rr = rng(3);
    const theta = Array.from({ length: 6 }, () => rr() - 0.5);
    const grads = Array.from({ length: 14 }, () => Array.from({ length: 6 }, () => (rr() - 0.5) * 2));
    for (const [name, opt, wd] of [["nadam", MLP_OPT.nadam, 0], ["nadam", MLP_OPT.nadam, 0.01], ["radam", MLP_OPT.radam, 0], ["radam", MLP_OPT.radam, 0.02], ["adamax", MLP_OPT.adamax, 0.01]] as const) {
      const e = pyRef<number[]>(py("models/mlp-ext/04.py"), { theta, grads, name, wd });
      const P = f64(theta);
      const G = alloc(ex, 48);
      const M = f64(new Array(6).fill(0));
      const V = f64(new Array(6).fill(0));
      const S = f64(new Array(6).fill(0));
      const outT = alloc(ex, 4);
      let t = 0;
      for (const gr of grads) {
        writeF64(ex, G, gr);
        expect(ex.mlpOptimizerStep(opt, P, G, M, V, 6, 0.01, 0.9, 0.999, 1e-8, wd, 0, 0, 0, t, outT, S, 0, 0)).toBe(0);
        t = readI32(ex, outT, 1)[0]!;
      }
      near(Array.from(readF64(ex, P, 6)), e, 1e-14, `${name} wd=${wd}`);
    }
  });

  it("schedules: warm restarts, linear decay, one-cycle = PyTorch formulas", () => {
    try {
      expect(ex.mlpSetScheduleOptions(0, 1 / 3, 2, 0.25, 20, 1e3, 1, 0.8, 0.95)).toBe(0);
      const e = pyRef<{ wr: number[]; lin: number[]; oc: number[][] }>(py("models/mlp-ext/05.py"));
      near(Array.from({ length: 46 }, (_, ep) => ex.mlpScheduleLrExt(0.1, MLP_SCHED.cosine_restarts, ep, 3, 0.001)), e.wr, 1e-15, "warm restarts");
      near(Array.from({ length: 12 }, (_, ep) => ex.mlpScheduleLrExt(0.1, MLP_SCHED.linear, ep, 8, 0.2)), e.lin, 1e-15, "linear");
      const ol = alloc(ex, 8);
      const om = alloc(ex, 8);
      const got = Array.from({ length: 37 }, (_, s) => {
        expect(ex.mlpOneCycle(s, 37, 0.05, ol, om)).toBe(0);
        return [readF64(ex, ol, 1)[0]!, readF64(ex, om, 1)[0]!];
      });
      near(got.flat(), e.oc.flat(), 1e-15, "one-cycle");
    } finally {
      ex.mlpResetOptions();
    }
  });

  it("initialisations: PyTorch default bounds, LeCun / He / Glorot variances", () => {
    const widths = [400, 300, 2];
    const nW = 400 * 300;
    const run = (kind: number) => {
      seedPrng(ex, 11n);
      const n = ex.mlpParamCount(i32(widths), 2);
      const P = alloc(ex, n * 8);
      try {
        expect(ex.mlpSetTrainingOptions(kind, 0, 0, 0, 0, 2, 0.5, 0.004)).toBe(0);
        expect(ex.mlpInitWeights(i32(widths), 2, P)).toBe(0);
      } finally {
        ex.mlpResetOptions();
      }
      return Array.from(readF64(ex, P, n));
    };
    const varOf = (a: number[]) => a.reduce((s, v) => s + v * v, 0) / a.length;
    const t = run(MLP_INIT.torch_default);
    const b = 1 / Math.sqrt(400);
    expect(t.slice(0, nW + 300).reduce((mx, v) => Math.max(mx, Math.abs(v)), 0)).toBeLessThanOrEqual(b);
    expect(t.slice(nW, nW + 300).some((v) => v !== 0)).toBe(true); // biases drawn too
    expect(Math.abs(varOf(t.slice(0, nW)) / (b * b / 3) - 1)).toBeLessThan(0.02);
    for (const [kind, v] of [[MLP_INIT.lecun_normal, 1 / 400], [MLP_INIT.lecun_uniform, 1 / 400], [MLP_INIT.he_uniform, 2 / 400], [MLP_INIT.he_normal, 2 / 400], [MLP_INIT.glorot_normal, 2 / 700], [MLP_INIT.glorot_uniform, 2 / 700]] as const) {
      const w = run(kind);
      expect(Math.abs(varOf(w.slice(0, nW)) / v - 1), `init ${kind}`).toBeLessThan(0.02);
      expect(w.slice(nW, nW + 300).every((x) => x === 0)).toBe(true);
    }
    // factory default unchanged by the option plumbing
    const d0 = run(MLP_INIT.default);
    seedPrng(ex, 11n);
    const P = alloc(ex, d0.length * 8);
    ex.mlpInitWeights(i32(widths), 2, P);
    expect(Array.from(readF64(ex, P, d0.length))).toEqual(d0);
  });

  it("L-BFGS = torch.optim.LBFGS algorithm (fixed step); backtracking variant decreases the loss", () => {
    const widths = [3, 4, 1];
    const nL = 2;
    const maxW = 4;
    const n = 3 * 4 + 4 + 4 + 1;
    const y = X.map((x) => Math.sin(x[0]!) + 0.5 * x[1]!);
    seedPrng(ex, 5n);
    const P = alloc(ex, n * 8);
    expect(ex.mlpInitWeights(i32(widths), nL, P)).toBe(0);
    const p0 = Array.from(readF64(ex, P, n));
    const scratch = alloc(ex, (3 * nL * maxW + 2 * maxW) * 8);
    const xs = f64(Xf);
    const ys = f64(y);
    const wp = i32(widths);
    const G = alloc(ex, n * 8);
    const closure = (p: number[]) => {
      const Pp = f64(p);
      const loss = ex.mlpLossGrad(xs, ys, N, wp, nL, MLP_ACT.tanh, 0, 0.01, 1, Pp, G, scratch, 0, 1, 0, 0);
      return { loss, g: Array.from(readF64(ex, G, n)) };
    };
    // torch.optim.LBFGS.step (line_search_fn=None), lr=1, history 5, max_iter 25
    const maxIter = 25;
    const H = 5;
    const lr = 1;
    const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i]!, 0);
    let th = p0.slice();
    let { loss, g: gr } = closure(th);
    let evals = 1;
    const dirs: number[][] = [];
    const stps: number[][] = [];
    const ro: number[] = [];
    let d: number[] = [];
    let t = lr;
    let hDiag = 1;
    let prevG: number[] = [];
    let nIter = 0;
    while (nIter < maxIter) {
      nIter++;
      if (nIter === 1) {
        d = gr.map((v) => -v);
        hDiag = 1;
      } else {
        const yv = gr.map((v, i) => v - prevG[i]!);
        const s = d.map((v) => v * t);
        const ys2 = dot(yv, s);
        if (ys2 > 1e-10) {
          if (dirs.length === H) {
            dirs.shift();
            stps.shift();
            ro.shift();
          }
          dirs.push(yv);
          stps.push(s);
          ro.push(1 / ys2);
          hDiag = ys2 / dot(yv, yv);
        }
        const al: number[] = new Array(dirs.length);
        let q = gr.map((v) => -v);
        for (let i = dirs.length - 1; i >= 0; i--) {
          al[i] = dot(stps[i]!, q) * ro[i]!;
          q = q.map((v, j) => v - al[i]! * dirs[i]![j]!);
        }
        d = q.map((v) => v * hDiag);
        for (let i = 0; i < dirs.length; i++) {
          const be = dot(dirs[i]!, d) * ro[i]!;
          d = d.map((v, j) => v + (al[i]! - be) * stps[i]![j]!);
        }
      }
      prevG = gr.slice();
      const prevLoss = loss;
      t = nIter === 1 ? Math.min(1, 1 / gr.reduce((s, v) => s + Math.abs(v), 0)) * lr : lr;
      const gtd = dot(gr, d);
      if (gtd > -1e-9) break;
      let ls = 0;
      th = th.map((v, i) => v + t * d[i]!);
      if (nIter !== maxIter) {
        ({ loss, g: gr } = closure(th));
        ls = 1;
      }
      evals += ls;
      if (nIter === maxIter) break;
      if (evals >= Math.floor((maxIter * 5) / 4)) break;
      if (Math.max(...gr.map(Math.abs)) <= 1e-7) break;
      if (Math.max(...d.map((v) => Math.abs(v * t))) <= 1e-9) break;
      if (Math.abs(loss - prevLoss) < 1e-9) break;
    }
    writeF64(ex, P, p0);
    const work = alloc(ex, ((2 * H + 4) * n + 2 * H) * 8);
    const hist = alloc(ex, maxIter * 8);
    const outL = alloc(ex, 8);
    const outI = alloc(ex, 4);
    expect(ex.mlpFitLbfgs(xs, ys, N, wp, nL, MLP_ACT.tanh, 0, 0.01, 1, P, G, scratch, work, hist, outL, outI, maxIter, H, lr, 1e-7, 1e-9, 0, 0, 1, 0, 0, 1)).toBe(0);
    expect(readI32(ex, outI, 1)[0]).toBe(nIter);
    near(Array.from(readF64(ex, P, n)), th, 1e-11, "lbfgs params");
    // backtracking (default in the app): monotone, below the start
    const fit = fitMlp(ex, Xf, y, 3, "regression", { hiddenLayers: [6], hiddenActivation: "tanh", optimizer: "lbfgs", epochs: 60, seed: 3n });
    for (let k = 1; k < fit.history.length; k++) expect(fit.history[k]!).toBeLessThanOrEqual(fit.history[k - 1]! + 1e-15);
    expect(fit.finalLoss).toBeLessThan(0.2 * fit.history[0]!);
    expect(fit.lbfgsIterations).toBe(fit.history.length);
  });

  it("fitMlp: per-layer activations at predict, Poisson exp link, class weights, new optimizers and schedules", () => {
    const yr = X.map((x) => Math.sin(x[0]!) + x[1]! * x[2]!);
    const acts: MlpHiddenAct[] = ["gelu", "selu"];
    const fit = fitMlp(ex, Xf, yr, 3, "regression", { hiddenLayers: [6, 5], layerActivations: acts, layerDropout: [0.2, 0.1], epochs: 15, batchSize: 8, seed: 9n });
    expect(fit.layerActivations).toEqual(acts);
    const pred = predictMlp(ex, Xf, fit).predictions;
    const ref = pyRef<number[]>(PYHEAD + py("models/mlp-ext/06.py"), { p: fit.params, w: fit.widths, X });
    near(pred, ref, 1e-12, "per-layer predict");
    // Poisson: exp of the network output
    const fp = fitMlp(ex, Xf, YC, 3, "regression", { hiddenLayers: [5], loss: "poisson", epochs: 30, learningRate: 0.01, seed: 2n });
    const pp = predictMlp(ex, Xf, fp).predictions;
    const refP = pyRef<number[]>(PYHEAD + py("models/mlp-ext/07.py"), { p: fp.params, w: fp.widths, X });
    near(pp, refP, 1e-12, "poisson predict");
    expect(() => fitMlp(ex, Xf, YC.map((v) => v - 5), 3, "regression", { loss: "poisson" })).toThrow(/non-negative/);
    // class weights change the fit; balanced = n / (K·n_k)
    const base = { hiddenLayers: [5], epochs: 20, seed: 4n };
    const a = fitMlp(ex, Xf, YM, 3, "multiclass", base);
    const b = fitMlp(ex, Xf, YM, 3, "multiclass", { ...base, classWeight: "balanced", labelSmoothing: 0.1 });
    const c = fitMlp(ex, Xf, YB, 3, "binary", { ...base, classificationLoss: "focal", focalGamma: 2, classWeight: { 0: 1, 1: 3 } });
    expect(a.params).not.toEqual(b.params);
    for (const f of [a, b, c]) expect(Number.isFinite(f.finalLoss)).toBe(true);
    // optimizers and schedules all train
    for (const o of [
      { optimizer: "nadam" as const },
      { optimizer: "radam" as const },
      { optimizer: "adamax" as const },
      { optimizer: "sgd" as const, momentum: 0.9, lrSchedule: "one_cycle" as const, learningRate: 0.05 },
      { optimizer: "adam" as const, lrSchedule: "one_cycle" as const, learningRate: 0.01 },
      { optimizer: "adam" as const, lrSchedule: "cosine_restarts" as const, scheduleStep: 5, scheduleTMult: 2, learningRate: 0.01 },
      { optimizer: "adam" as const, lrSchedule: "linear" as const, scheduleStep: 30, learningRate: 0.01, warmupEpochs: 5 },
      { optimizer: "adam" as const, lrSchedule: "plateau" as const, learningRate: 0.01, warmupEpochs: 3 },
      { optimizer: "adam" as const, hiddenActivation: "selu" as const, dropout: 0.1, init: "auto" as const },
      { optimizer: "adam" as const, hiddenActivation: "mish" as const, init: "torch_default" as const, batchNorm: true },
    ]) {
      const f = fitMlp(ex, Xf, yr, 3, "regression", { hiddenLayers: [8], epochs: 40, batchSize: 8, seed: 1n, learningRate: 0.005, ...o });
      expect(f.history.at(-1)!, JSON.stringify(o)).toBeLessThan(f.history[0]!);
    }
    expect(() => fitMlp(ex, Xf, yr, 3, "regression", { optimizer: "lbfgs", dropout: 0.2 })).toThrow(/L-BFGS/);
    // options do not leak into the next fit
    const f1 = fitMlp(ex, Xf, yr, 3, "regression", { hiddenLayers: [4], epochs: 3, seed: 8n });
    fitMlp(ex, Xf, yr, 3, "regression", { hiddenLayers: [4], epochs: 3, seed: 8n, init: "lecun_uniform", layerActivations: ["gelu"], warmupEpochs: 2 });
    const f2 = fitMlp(ex, Xf, yr, 3, "regression", { hiddenLayers: [4], epochs: 3, seed: 8n });
    expect(f2.params).toEqual(f1.params);
  });

  it("registry: new MLP parameters reach the engine", () => {
    const spec = getAlgorithm("mlp")!;
    const yr = X.map((x) => Math.sin(x[0]!) + x[1]!);
    const params = { ...Object.fromEntries(spec.params.map((p) => [p.name, p.default])), hiddenLayers: [6, 4], layerActivations: ["silu", "softsign"], optimizer: "lbfgs", learningRate: 1, epochs: 30, seed: 1 };
    const out = spec.fit(ex, { X: Xf, nFeatures: 3, nRows: N, y: yr, task: "regression" } as never, params as never);
    expect(out.state.layerActivations).toEqual(["silu", "softsign"]);
    expect(out.state.optimizer).toBe("lbfgs");
    expect(() => spec.fit(ex, { X: Xf, nFeatures: 3, nRows: N, y: yr, task: "regression" } as never, { ...params, layerActivations: ["swish"] } as never)).toThrow(/Unknown activation/);
    expect(MLP_LOSS.log_cosh).toBe(5);
  });
});
