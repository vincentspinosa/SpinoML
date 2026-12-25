/** The 10 MLP optimizers against torch.optim: identical parameters and gradient sequences, every option (Proving scientific accuracy §3.4.2). */
import { MLP_ACT, MLP_OPT } from "../../../../src/engine/mlp-api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { alloc, f64, i32, readF64 } from "./mlp.shared";

interface H { lr: number; b1: number; b2: number; eps: number; wd: number; momentum: number; dampening: number; nesterov: number; amsgrad: number; centered: number; lr_decay: number; md: number }
const BASE: H = { lr: 0.01, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0, momentum: 0, dampening: 0, nesterov: 0, amsgrad: 0, centered: 0, lr_decay: 0, md: 0.004 };

function run(ex: EngineExports, name: keyof typeof MLP_OPT, theta: number[], grads: number[][], h: H): number[] {
  const n = theta.length;
  const P = f64(ex, theta);
  const G = alloc(ex, n * 8);
  const M = f64(ex, Array(n).fill(0));
  const V = f64(ex, Array(n).fill(0));
  const S = f64(ex, Array(n).fill(0));
  const outT = alloc(ex, 4);
  const slot = name === "adagrad" ? h.lr_decay : h.momentum;
  let t = 0;
  try {
    if (ex.mlpSetTrainingOptions(0, 0, 0, 0, 0, 2, 0.5, h.md) !== 0) throw new Error("options refused");
    for (const g of grads) {
      ex.memory; // grads written below
      const gp = f64(ex, g);
      for (let i = 0; i < n; i++) new Float64Array(ex.memory.buffer, G, n)[i] = new Float64Array(ex.memory.buffer, gp, n)[i]!;
      const rc = ex.mlpOptimizerStep(MLP_OPT[name], P, G, M, V, n, h.lr, h.b1, h.b2, h.eps, h.wd, slot, h.dampening, h.nesterov, t, outT, S, h.amsgrad, h.centered);
      if (rc !== 0) throw new Error(`step refused (${rc})`);
      t = new Int32Array(ex.memory.buffer, outT, 1)[0]!;
    }
  } finally {
    ex.mlpResetOptions();
  }
  return Array.from(readF64(ex, P, n));
}

const seq = (seed: number, n: number, steps: number, scale: number) => { const r = seeded(seed); return { theta: Array.from({ length: n }, () => r() - 0.5), grads: Array.from({ length: steps }, (_, k) => Array.from({ length: n }, () => (r() - 0.5) * 2 * scale * (k % 7 === 3 ? 10 : 1))) }; };
const ocase = (name: keyof typeof MLP_OPT, label: string, seed: number, steps: number, h: Partial<H>, scale = 1, n = 7): AnnexCase => {
  const { theta, grads } = seq(seed, n, steps, scale);
  const hh = { ...BASE, ...h };
  return { name: `${label}: ${steps} steps`, input: { what: "optimizer", name, theta, grads, h: hh }, spino: (ex) => run(ex, name, theta, grads, hh) };
};
type Opt = Exclude<keyof typeof MLP_OPT, "lbfgs">;
const VARIANTS: Record<Opt, Array<[string, Partial<H>]>> = {
  sgd: [["plain", { lr: 0.1 }], ["momentum 0.9", { momentum: 0.9 }], ["momentum, dampening 0.3", { momentum: 0.9, dampening: 0.3 }], ["Nesterov", { momentum: 0.8, nesterov: 1 }], ["weight decay", { wd: 0.05, momentum: 0.5 }]],
  adam: [["defaults", {}], ["AMSGrad", { amsgrad: 1 }], ["weight decay (L2)", { wd: 0.05 }], ["β 0.5 / 0.9", { b1: 0.5, b2: 0.9 }], ["eps 1e-3", { eps: 1e-3, lr: 0.1 }]],
  adamw: [["defaults", { wd: 0.01 }], ["AMSGrad", { wd: 0.01, amsgrad: 1 }], ["decay 0.1", { wd: 0.1 }], ["β 0.8 / 0.99", { b1: 0.8, b2: 0.99, wd: 0.02 }], ["no decay", { wd: 0 }]],
  rmsprop: [["α 0.99", { b2: 0.99 }], ["centered", { b2: 0.99, centered: 1 }], ["momentum 0.9", { b2: 0.9, momentum: 0.9 }], ["centered + momentum", { b2: 0.95, momentum: 0.5, centered: 1 }], ["weight decay", { b2: 0.99, wd: 0.05 }]],
  adagrad: [["defaults", { eps: 1e-10 }], ["lr decay 0.01", { lr_decay: 0.01, eps: 1e-10 }], ["weight decay", { wd: 0.05, eps: 1e-10 }], ["lr 0.5", { lr: 0.5, eps: 1e-10 }], ["eps 1e-6", { eps: 1e-6 }]],
  adadelta: [["ρ 0.9", { lr: 1, b2: 0.9, eps: 1e-6 }], ["ρ 0.95", { lr: 1, b2: 0.95, eps: 1e-6 }], ["lr 0.5", { lr: 0.5, b2: 0.9, eps: 1e-6 }], ["weight decay", { lr: 1, b2: 0.9, eps: 1e-6, wd: 0.05 }], ["eps 1e-4", { lr: 1, b2: 0.9, eps: 1e-4 }]],
  nadam: [["defaults", { lr: 0.002 }], ["momentum decay 0.01", { lr: 0.002, md: 0.01 }], ["weight decay", { lr: 0.002, wd: 0.05 }], ["β 0.8 / 0.99", { lr: 0.002, b1: 0.8, b2: 0.99 }], ["lr 0.05", { lr: 0.05 }]],
  radam: [["defaults", { lr: 0.001 }], ["weight decay", { lr: 0.001, wd: 0.05 }], ["β 0.8 / 0.99", { lr: 0.001, b1: 0.8, b2: 0.99 }], ["lr 0.05", { lr: 0.05 }], ["eps 1e-4", { lr: 0.01, eps: 1e-4 }]],
  adamax: [["defaults", { lr: 0.002 }], ["weight decay", { lr: 0.002, wd: 0.05 }], ["β 0.8 / 0.99", { lr: 0.002, b1: 0.8, b2: 0.99 }], ["lr 0.05", { lr: 0.05 }], ["eps 1e-4", { lr: 0.01, eps: 1e-4 }]],
};

const items: Record<string, Parameters<typeof annexSuite>[0]["items"][string]> = {};
for (const [name, vs] of Object.entries(VARIANTS) as Array<[Opt, Array<[string, Partial<H>]>]>) {
  items[name] = {
    cases: () => vs.flatMap(([label, h], i) => [ocase(name, label, 100 * i + name.length, 1, h), ocase(name, label, 100 * i + 7, 100, h, 0.3)]),
    edge: () => [ocase(name, "zero gradients", 1, 10, vs[0]![1], 0), ocase(name, "large gradients (×1e6)", 2, 20, vs[0]![1], 1e6)],
    fuzz: { seed: 9950 + name.length, count: 20, make: (r) => ocase(name, "", Math.floor(r() * 1e6), 1 + Math.floor(r() * 60), vs[Math.floor(r() * vs.length)]![1], 10 ** (2 * r() - 1), 1 + Math.floor(r() * 9)) },
  };
}

// torch.optim.LBFGS (line_search_fn None, fixed step) on a network's mean squared error.
function lcase(name: string, corpus: string, widths: number[], act: number, seed: number, h: { lr: number; max_iter: number; history: number; tol_grad: number; tol_change: number }, rows = 40): AnnexCase {
  const t = loadCorpus(corpus);
  const X = t.matrix().slice(0, rows).map((r) => r.slice(0, widths[0]));
  const yRaw = t.numeric(t.entry.target!).slice(0, rows).map((v) => v!);
  const s = Math.max(...yRaw.map(Math.abs)) || 1;
  const y = yRaw.map((v) => v / s);
  const r = seeded(seed);
  const nP = widths.slice(0, -1).reduce((a, fi, L) => a + fi * widths[L + 1]! + widths[L + 1]!, 0);
  const theta = Array.from({ length: nP }, () => r() - 0.5);
  return {
    name: `${name} on ${corpus}`, corpus,
    input: { what: "optimizer", name: "lbfgs", theta, X, y, widths, act, h },
    spino: (ex) => {
      const nL = widths.length - 1;
      const maxW = Math.max(...widths);
      const P = f64(ex, theta);
      const H = h.history;
      const work = alloc(ex, ((2 * H + 4) * nP + 2 * H) * 8);
      try {
        if (ex.mlpSetLayerOptions(i32(ex, Array(nL - 1).fill(act)), 0, nL - 1, 0) !== 0) throw new Error("layer options refused");
        const rc = ex.mlpFitLbfgs(f64(ex, X.flat()), f64(ex, y), X.length, i32(ex, widths), nL, act, 0, 0.01, 1, P, alloc(ex, nP * 8), alloc(ex, (3 * nL * maxW + 2 * maxW) * 8 * rows), work, alloc(ex, (h.max_iter + 1) * 8), alloc(ex, 8), alloc(ex, 4), h.max_iter, H, h.lr, h.tol_grad, h.tol_change, 0, 0, 1, 0, 0, 1);
        if (rc !== 0 && rc !== -5) throw new Error(`lbfgs failed (${rc})`);
      } finally {
        ex.mlpResetOptions();
      }
      return Array.from(readF64(ex, P, nP));
    },
  };
}
const LH = { lr: 1, max_iter: 25, history: 5, tol_grad: 1e-7, tol_change: 1e-9 };
items.lbfgs = {
  tol: 1e-9,
  cases: () => [
    lcase("tanh, 4 hidden", "reg_small", [3, 4, 1], MLP_ACT.tanh, 1, LH),
    lcase("tanh, 4 hidden", "reg_medium", [3, 4, 1], MLP_ACT.tanh, 2, LH),
    lcase("sigmoid, 5 hidden", "diabetes", [3, 5, 1], MLP_ACT.sigmoid, 3, LH),
    lcase("softplus, two layers", "reg_small", [3, 4, 3, 1], MLP_ACT.softplus, 4, LH),
    // Long runs on the convex network only: on a hidden layer, torch itself moves by 1e-5 after 50 iterations
    // (0.1 after 100) when the start is perturbed by 1e-15 — the iteration amplifies rounding.
    lcase("history 10, 50 iterations, convex", "reg_medium", [3, 1], MLP_ACT.tanh, 5, { ...LH, history: 10, max_iter: 50 }),
    lcase("history 2", "diabetes", [3, 4, 1], MLP_ACT.tanh, 6, { ...LH, history: 2 }),
    lcase("lr 0.5", "reg_small", [3, 4, 1], MLP_ACT.tanh, 7, { ...LH, lr: 0.5 }),
    lcase("silu", "reg_medium", [3, 6, 1], MLP_ACT.silu, 8, LH),
    lcase("linear (convex)", "diabetes", [3, 1], MLP_ACT.tanh, 9, LH),
    lcase("gelu", "reg_small", [3, 5, 1], MLP_ACT.gelu, 10, LH),
    lcase("100 iterations, convex", "diabetes", [3, 1], MLP_ACT.tanh, 13, { ...LH, max_iter: 100, history: 7 }),
  ],
  edge: () => [lcase("stops on the gradient tolerance (loose)", "reg_small", [3, 4, 1], MLP_ACT.tanh, 11, { ...LH, tol_grad: 1e-2 }), lcase("one iteration", "reg_small", [3, 4, 1], MLP_ACT.tanh, 12, { ...LH, max_iter: 1 })],
};

annexSuite({ url: import.meta.url, component: "mlp-optimizer", script: "annex/mlp_torch.py", tol: 1e-12, items });
