/** The MLP losses (6 regression, 2 classification), value and gradient through a network, against torch autograd (Proving scientific accuracy §3.4). */
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { alloc, f64, i32, readF64 } from "./mlp.shared";

interface L { widths: number[]; acts: number[]; task: number; loss: number; delta?: number; q?: number; cw?: number[]; smooth?: number; focal?: number }

function lossGrad(ex: EngineExports, c: L, X: number[][], y: number[], params: number[]): number[] {
  const nL = c.widths.length - 1;
  const maxW = Math.max(...c.widths);
  const G = alloc(ex, params.length * 8);
  try {
    if (ex.mlpSetLayerOptions(i32(ex, c.acts), 0, c.acts.length, 0) !== 0) throw new Error("layer options refused");
    if (ex.mlpSetTrainingOptions(0, c.cw ? f64(ex, c.cw) : 0, c.cw?.length ?? 0, c.smooth ?? 0, c.focal !== undefined ? 1 : 0, c.focal ?? 2, c.q ?? 0.5, 0.004) !== 0) throw new Error("training options refused");
    const loss = ex.mlpLossGrad(f64(ex, X.flat()), f64(ex, y), X.length, i32(ex, c.widths), nL, 1, c.task, 0.01, 1, f64(ex, params), G, alloc(ex, (3 * nL * maxW + 2 * maxW) * 8 * Math.max(1, X.length)), c.loss, c.delta ?? 1, 0, 0);
    return [loss, ...readF64(ex, G, params.length)];
  } finally {
    ex.mlpResetOptions();
  }
}

const nParams = (w: number[]) => w.slice(0, -1).reduce((s, fi, L) => s + fi * w[L + 1]! + w[L + 1]!, 0);
function lcase(name: string, c: L, corpus: string, seed: number, transformY?: (v: number) => number, rows = 40, pscale = 1): AnnexCase {
  const t = loadCorpus(corpus);
  const X = t.matrix().slice(0, rows).map((r) => r.slice(0, c.widths[0]));
  const raw = t.text(t.entry.target!).slice(0, rows);
  const u = [...new Set(raw)].sort();
  const y = c.task === 0 ? raw.map((v) => (transformY ? transformY(+v) : +v)) : raw.map((v) => u.indexOf(v) % (c.task === 1 ? 2 : c.widths.at(-1)!));
  const r = seeded(seed);
  const params = Array.from({ length: nParams(c.widths) }, () => pscale * (r() - 0.5));
  return { name: `${name} on ${corpus}`, corpus, input: { what: "loss", ...c, params, X, y }, spino: (ex) => lossGrad(ex, c, X, y, params) };
}

const REG = ["reg_small", "reg_medium", "diabetes", "edge_collinear"];
const ACTS = [[4, 6], [7, 8], [1, 9], [10, 13], [5, 11]];
const reg = (loss: number, extra: (i: number) => Partial<L>, ty?: (v: number) => number) => ({
  cases: () => Array.from({ length: 10 }, (_, i) => lcase(`case ${i + 1}`, { widths: [3, 5, 4, 1], acts: ACTS[i % 5]!, task: 0, loss, ...extra(i) }, REG[i % 4]!, 400 + i, ty)),
  edge: () => [
    lcase("zero residuals (all parameters 0, y = 0)", { widths: [3, 4, 1], acts: [4], task: 0, loss, ...extra(0) }, "reg_small", 1, () => 0, 20, 0),
    lcase("one hidden unit, one row", { widths: [3, 1, 1], acts: [1], task: 0, loss, ...extra(1) }, "reg_small", 2, ty, 1),
  ],
  fuzz: { seed: 9400 + loss, count: 20, make: (r: () => number, i: number) => lcase("", { widths: [3, 1 + Math.floor(r() * 6), 1], acts: [[1, 4, 6, 8, 10][Math.floor(r() * 5)]!], task: 0, loss, ...extra(i) }, REG[i % 4]!, Math.floor(r() * 1e6), ty, 5 + Math.floor(r() * 30)) },
});
const scale = (v: number) => v / 100; // diabetes-sized targets would saturate log-cosh / Poisson
const CLS = ["bin_small", "bin_medium", "breast_cancer", "edge_imbalance"];
const MC = ["multi_small", "multi_medium", "iris", "wine"];

annexSuite({
  url: import.meta.url,
  component: "mlp-loss",
  script: "annex/mlp_torch.py",
  tol: 1e-11,
  items: {
    mse: reg(0, () => ({}), scale),
    mae: reg(1, () => ({}), scale),
    huber: reg(2, (i) => ({ delta: [1, 0.1, 2.5, 0.5][i % 4]! }), scale),
    poisson: reg(3, () => ({}), (v) => Math.round(Math.abs(v) % 7)),
    pinball: reg(4, (i) => ({ q: [0.5, 0.1, 0.9, 0.3][i % 4]! }), scale),
    log_cosh: reg(5, () => ({}), scale),
    cross_entropy: {
      cases: () => [
        ...CLS.map((c, i) => lcase("binary, label smoothing 0.1 and class weights", { widths: [3, 5, 4, 1], acts: ACTS[i]!, task: 1, loss: 0, cw: [0.7, 2], smooth: 0.1 }, c, 500 + i)),
        ...CLS.slice(0, 2).map((c, i) => lcase("binary", { widths: [3, 5, 1], acts: [ACTS[i + 2]![0]!], task: 1, loss: 0 }, c, 510 + i)),
        ...MC.map((c, i) => lcase("multiclass, weights and smoothing 0.2", { widths: [3, 5, 4, 3], acts: ACTS[i]!, task: 2, loss: 0, cw: [1, 2, 0.5], smooth: 0.2 }, c, 520 + i)),
      ],
      edge: () => [
        lcase("extreme logits (parameters ×100)", { widths: [3, 4, 3], acts: [1], task: 2, loss: 0 }, "iris", 7, undefined, 40, 100),
        lcase("all parameters 0 (uniform probabilities)", { widths: [3, 4, 1], acts: [4], task: 1, loss: 0 }, "bin_small", 8, undefined, 30, 0),
      ],
      fuzz: { seed: 9410, count: 20, make: (r: () => number, i: number) => lcase("", { widths: [3, 1 + Math.floor(r() * 6), i % 2 ? 1 : 3], acts: [[1, 4, 6][Math.floor(r() * 3)]!], task: i % 2 ? 1 : 2, loss: 0, smooth: r() < 0.5 ? 0 : 0.3 * r() }, i % 2 ? CLS[i % 4]! : MC[i % 4]!, Math.floor(r() * 1e6), undefined, 5 + Math.floor(r() * 30)) },
    },
    focal: {
      cases: () => [
        ...CLS.map((c, i) => lcase(`binary, γ ${[2, 1, 0.5, 3][i]}`, { widths: [3, 5, 4, 1], acts: ACTS[i]!, task: 1, loss: 0, focal: [2, 1, 0.5, 3][i]!, ...(i % 2 ? { cw: [1.5, 0.5] } : {}) }, c, 600 + i)),
        ...MC.map((c, i) => lcase(`multiclass, γ ${[1.5, 2, 0.5, 4][i]}`, { widths: [3, 5, 4, 3], acts: ACTS[i + 1]!, task: 2, loss: 0, focal: [1.5, 2, 0.5, 4][i]!, ...(i % 2 ? { cw: [1, 2, 0.5] } : {}) }, c, 610 + i)),
        lcase("binary, γ 2, one hidden layer", { widths: [3, 5, 1], acts: [6], task: 1, loss: 0, focal: 2 }, "bin_medium", 620),
        lcase("multiclass, γ 1", { widths: [3, 6, 3], acts: [8], task: 2, loss: 0, focal: 1 }, "multi_medium", 621),
      ],
      edge: () => [
        lcase("γ = 0 (equals cross-entropy)", { widths: [3, 4, 3], acts: [4], task: 2, loss: 0, focal: 0 }, "iris", 9),
        lcase("saturated logits (parameters ×100), binary", { widths: [3, 4, 1], acts: [1], task: 1, loss: 0, focal: 2 }, "bin_small", 10, undefined, 30, 100),
      ],
      fuzz: { seed: 9420, count: 20, make: (r: () => number, i: number) => lcase("", { widths: [3, 1 + Math.floor(r() * 6), i % 2 ? 1 : 3], acts: [[1, 4, 6][Math.floor(r() * 3)]!], task: i % 2 ? 1 : 2, loss: 0, focal: 4 * r() }, i % 2 ? CLS[i % 4]! : MC[i % 4]!, Math.floor(r() * 1e6), undefined, 5 + Math.floor(r() * 30)) },
    },
  },
});
