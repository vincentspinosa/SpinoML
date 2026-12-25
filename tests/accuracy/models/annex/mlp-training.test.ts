/**
 * MLP training against PyTorch (Proving scientific accuracy §3.4): whole mini-batch runs from SpinoML's initial
 * weights — dropout with SpinoML's dropout-stream draws injected as masks, L1 / L2 penalties, class weights,
 * early stopping on given validation rows — and the components (weight penalties, BatchNorm1d, class-weight
 * multipliers = sklearn compute_class_weight).
 */
import { nextF64, seedPrng, selectStream } from "../../../../src/engine/api";
import { computeClassWeightMultipliers } from "../../../../src/engine/kernel-svm-api";
import { fitMlp, MLP_ACT, type MlpFitOptions } from "../../../../src/engine/mlp-api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { classIds } from "../../predictions/metrics/supervised.shared";
import { seeded } from "../../datasets";
import { alloc, f64, i32, readF64 } from "./mlp.shared";

type Task = "regression" | "binary" | "multiclass";
const TASK = { regression: 0, binary: 1, multiclass: 2 } as const;
function data(corpus: string, task: Task, rows: number) {
  const t = loadCorpus(corpus);
  const X = t.matrix().slice(0, rows);
  // Standardized features (the scale is irrelevant to the comparison, it keeps the runs well conditioned).
  const p = X[0]!.length;
  const mu = Array.from({ length: p }, (_, j) => X.reduce((s, r) => s + r[j]!, 0) / X.length);
  const sd = Array.from({ length: p }, (_, j) => Math.sqrt(X.reduce((s, r) => s + (r[j]! - mu[j]!) ** 2, 0) / X.length) || 1);
  const Xs = X.map((r) => r.map((v, j) => (v - mu[j]!) / sd[j]!));
  const yAll = task === "regression" ? t.numeric(t.entry.target!).map((v) => v!) : classIds(corpus).y;
  let y = yAll.slice(0, rows);
  if (task === "regression") { const m = y.reduce((s, v) => s + v, 0) / y.length; const s = Math.sqrt(y.reduce((a, v) => a + (v - m) ** 2, 0) / y.length) || 1; y = y.map((v) => (v - m) / s); }
  return { X: Xs, y };
}

function tcase(name: string, corpus: string, task: Task, rows: number, opts: MlpFitOptions, valRows = 0, tol = 1e-10): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `${name} (${corpus}, ${rows} rows)`, corpus, tol,
    get input() { return inp; },
    spino: (ex: EngineExports) => {
      const all = data(corpus, task, rows + valRows);
      const X = all.X.slice(0, rows), y = all.y.slice(0, rows);
      const Xval = all.X.slice(rows), yval = all.y.slice(rows);
      const nF = X[0]!.length;
      const nClasses = task === "regression" ? undefined : Math.max(...all.y) + 1;
      const base: MlpFitOptions = { ...opts, shuffle: false, ...(nClasses ? { nClasses } : {}), ...(valRows ? { earlyStopping: true, Xval: Xval.flat(), yval } : {}) };
      const { Xval: _xv, yval: _yv, ...noVal } = base;
      const init = fitMlp(ex, X.flat(), y, nF, task, { ...noVal, optimizer: "sgd", momentum: 0, learningRate: 1e-300, epochs: 1, dropout: 0, l1Penalty: 0, l2Penalty: 0, earlyStopping: false, weightDecay: 0 }).params
        // One SGD step at lr 1e-300 leaves the weights as initialized; the zero-initialized biases move by
        // ~1e-300·g, which would decide ReLU'(0) where a pre-activation is exactly 0: put them back to 0.
        .map((v) => (Math.abs(v) < 1e-200 ? 0 : v));
      const fit = fitMlp(ex, X.flat(), y, nF, task, base);
      const hidden = opts.hiddenLayers!;
      let draws: number[] = [];
      if (opts.dropout) {
        seedPrng(ex, opts.seed!);
        selectStream(ex, "mlp_dropout");
        draws = Array.from({ length: (opts.epochs ?? 1) * rows * hidden.reduce((a, b) => a + b, 0) }, () => nextF64(ex));
      }
      const nOut = task === "multiclass" ? nClasses! : 1;
      const cw = opts.classWeight != null ? computeClassWeightMultipliers(Array.from({ length: Math.max(nOut, 2) }, (_, k) => k), y, opts.classWeight) : null;
      inp = {
        what: "train", widths: [nF, ...hidden, nOut], act: MLP_ACT[opts.hiddenActivation ?? "relu"], task: TASK[task], X, y, init, epochs: opts.epochs, batch: opts.batchSize,
        opt: { name: opts.optimizer, lr: opts.learningRate, momentum: opts.momentum ?? 0 }, dropout: opts.dropout ?? 0, draws, alpha: opts.hiddenActivation === "selu" && opts.alphaDropout !== false,
        l1: opts.l1Penalty ?? 0, l2: opts.l2Penalty ?? 0, cw,
        ...(valRows ? { Xval, yval, patience: opts.patience ?? 5, minImprovement: opts.minImprovement ?? 0 } : {}),
      };
      return [...fit.params, ...(valRows ? [fit.earlyStoppedEpoch ?? -1] : [])];
    },
  } as AnnexCase;
}
const A = (lr = 0.01) => ({ optimizer: "adam" as const, learningRate: lr });
const S = (lr = 0.05, momentum = 0.9) => ({ optimizer: "sgd" as const, learningRate: lr, momentum });

function pcase(name: string, widths: number[], l1: number, l2: number, seed: number): AnnexCase {
  const r = seeded(seed);
  const n = widths.slice(0, -1).reduce((s, w, L) => s + w * widths[L + 1]! + widths[L + 1]!, 0);
  const params = Array.from({ length: n }, (_, i) => (i % 7 === 3 ? 0 : (r() - 0.5) * 2));
  return {
    name: `${name}: widths ${widths.join("-")}, l1 ${l1}, l2 ${l2}`, tol: 1e-13,
    input: { what: "penalties", params, widths, l1, l2 },
    spino: (ex) => { const g = f64(ex, new Array(n).fill(0)); const out = alloc(ex, 8); if (ex.mlpWeightPenalties(f64(ex, params), g, i32(ex, widths), widths.length - 1, l1, l2, 1, out) !== 0) throw new Error("refused"); return [readF64(ex, out, 1)[0]!, ...readF64(ex, g, n)]; },
  };
}
function bncase(N: number, C: number, momentum: number, eps: number, seed: number, scale = 1): AnnexCase {
  const r = seeded(seed);
  const v = (k: number, s = 1, o = 0) => Array.from({ length: k }, () => o + (r() - 0.5) * 2 * s);
  const x = v(N * C, 3 * scale, 1), gamma = v(C, 1, 1), beta = v(C, 0.5), rm = v(C, 0.2), rv = v(C, 0.3, 1.2), dout = v(N * C);
  return {
    name: `BatchNorm1d N ${N}, C ${C}, momentum ${momentum}, eps ${eps}${scale !== 1 ? `, scale ${scale}` : ""}`, tol: 1e-11,
    input: { what: "batch_norm", N, C, momentum, eps, x, gamma, beta, rm, rv, dout },
    spino: (ex) => {
      const g = f64(ex, gamma), b = f64(ex, beta), RM = f64(ex, rm), RV = f64(ex, rv);
      const out = alloc(ex, N * C * 8), xhat = alloc(ex, N * C * 8), mean = alloc(ex, C * 8), inv = alloc(ex, C * 8);
      if (ex.mlpBatchNormTrainForward(f64(ex, x), N, C, g, b, RM, RV, momentum, eps, out, xhat, mean, inv) !== 0) throw new Error("refused");
      const ev = alloc(ex, N * C * 8);
      ex.mlpBatchNormEvalForward(f64(ex, x), N, C, g, b, RM, RV, eps, ev);
      const dx = alloc(ex, N * C * 8), dg = alloc(ex, C * 8), db = alloc(ex, C * 8);
      ex.mlpBatchNormTrainBackward(f64(ex, dout), xhat, mean, inv, g, N, C, dx, dg, db);
      return [...readF64(ex, out, N * C), ...readF64(ex, RM, C), ...readF64(ex, RV, C), ...readF64(ex, ev, N * C), ...readF64(ex, dx, N * C), ...readF64(ex, dg, C), ...readF64(ex, db, C)];
    },
  };
}
function cwcase(corpus: string, cw: Record<number, number> | "balanced"): AnnexCase {
  const y = classIds(corpus).y;
  const classes = [...new Set(y)].sort((a, b) => a - b);
  return { name: `${corpus}: ${cw === "balanced" ? "balanced" : JSON.stringify(cw)}`, corpus, tol: 1e-15, input: { what: "class_weight", classes, y, cw }, spino: () => computeClassWeightMultipliers(classes, y, cw) };
}

annexSuite({
  url: import.meta.url,
  component: "mlp-training",
  script: "annex/mlp_torch.py",
  items: {
    dropout: {
      cases: () => [
        tcase("p 0.2, Adam, batch 8", "reg_medium", "regression", 48, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 8, dropout: 0.2, seed: 1n }),
        tcase("p 0.5, two layers, SGD", "reg_medium", "regression", 40, { hiddenLayers: [6, 4], ...S(0.01), epochs: 3, batchSize: 10, dropout: 0.5, seed: 2n }),
        tcase("p 0.1, full batch", "diabetes", "regression", 60, { hiddenLayers: [8], ...A(), epochs: 5, batchSize: 60, dropout: 0.1, seed: 3n }),
        tcase("p 0.3, tanh", "reg_small", "regression", 40, { hiddenLayers: [5], hiddenActivation: "tanh", ...A(), epochs: 4, batchSize: 7, dropout: 0.3, seed: 4n }),
        tcase("p 0.25, binary", "bin_medium", "binary", 48, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 12, dropout: 0.25, seed: 5n }),
        tcase("p 0.4, multiclass", "iris", "multiclass", 60, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 15, dropout: 0.4, seed: 6n }),
        tcase("p 0.2, three layers", "wine", "multiclass", 60, { hiddenLayers: [6, 5, 4], ...A(), epochs: 3, batchSize: 20, dropout: 0.2, seed: 7n }),
        tcase("p 0.6, batch 1", "reg_small", "regression", 20, { hiddenLayers: [4], ...S(0.01, 0), epochs: 2, batchSize: 1, dropout: 0.6, seed: 8n }),
        tcase("p 0.15, SGD momentum", "diabetes", "regression", 50, { hiddenLayers: [6, 3], ...S(0.02), epochs: 4, batchSize: 16, dropout: 0.15, seed: 9n }),
        tcase("SELU with alpha dropout p 0.2", "reg_medium", "regression", 40, { hiddenLayers: [6], hiddenActivation: "selu", ...A(), epochs: 3, batchSize: 8, dropout: 0.2, seed: 10n }),
      ],
      edge: () => [tcase("p 0.9", "reg_small", "regression", 20, { hiddenLayers: [5], ...A(), epochs: 2, batchSize: 5, dropout: 0.9, seed: 11n })],
    },
    penalties: {
      cases: () => [
        pcase("L2", [3, 4, 1], 0, 0.01, 1), pcase("L1", [3, 4, 1], 0.01, 0, 2), pcase("L1 + L2", [5, 6, 3, 2], 0.003, 0.02, 3), pcase("large", [10, 8, 1], 0.5, 1.5, 4), pcase("tiny", [4, 2, 1], 1e-8, 1e-9, 5),
        tcase("L2 0.01 in training", "reg_medium", "regression", 40, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 10, l2Penalty: 0.01, seed: 12n }),
        tcase("L1 0.001 in training", "diabetes", "regression", 40, { hiddenLayers: [6], ...S(0.01), epochs: 4, batchSize: 10, l1Penalty: 0.001, seed: 13n }),
        tcase("L1 + L2 in training, binary", "bin_medium", "binary", 40, { hiddenLayers: [5], ...A(), epochs: 4, batchSize: 10, l1Penalty: 0.001, l2Penalty: 0.01, seed: 14n }),
        tcase("L2 0.1 in training, multiclass", "iris", "multiclass", 75, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 15, l2Penalty: 0.1, seed: 15n }),
        tcase("L1 0.01, two layers", "reg_small", "regression", 30, { hiddenLayers: [5, 3], ...A(), epochs: 4, batchSize: 6, l1Penalty: 0.01, seed: 16n }),
      ],
      edge: () => [pcase("weights exactly 0 (sub-gradient 0)", [2, 3, 1], 0.1, 0, 6)],
    },
    batch_norm: {
      cases: () => [bncase(8, 3, 0.1, 1e-5, 1), bncase(32, 5, 0.1, 1e-5, 2), bncase(2, 4, 0.1, 1e-5, 3), bncase(16, 1, 0.5, 1e-3, 4), bncase(64, 8, 0.01, 1e-5, 5), bncase(10, 6, 0.9, 1e-2, 6), bncase(5, 5, 1, 1e-5, 7), bncase(100, 2, 0.1, 1e-5, 8, 1e3), bncase(12, 3, 0.1, 1e-5, 9, 1e-3), bncase(7, 7, 0.3, 1e-4, 10)],
      edge: () => [bncase(4, 2, 0.1, 1e-5, 11, 1e-9)],
    },
    early_stopping: {
      cases: () => [
        tcase("patience 2", "reg_medium", "regression", 40, { hiddenLayers: [6], ...A(0.05), epochs: 30, batchSize: 10, patience: 2, seed: 20n }, 20),
        tcase("patience 3, min improvement 0.01", "diabetes", "regression", 40, { hiddenLayers: [6], ...A(0.05), epochs: 30, batchSize: 10, patience: 3, minImprovement: 0.01, seed: 21n }, 20),
        tcase("patience 5 (budget runs out)", "reg_medium", "regression", 30, { hiddenLayers: [5], ...A(0.001), epochs: 6, batchSize: 10, patience: 5, seed: 22n }, 15),
        tcase("patience 1, SGD", "reg_medium", "regression", 40, { hiddenLayers: [5], ...S(0.05), epochs: 20, batchSize: 8, patience: 1, seed: 23n }, 20),
        tcase("binary", "bin_medium", "binary", 40, { hiddenLayers: [5], ...A(0.05), epochs: 25, batchSize: 10, patience: 2, seed: 24n }, 20),
        tcase("multiclass", "iris", "multiclass", 60, { hiddenLayers: [5], ...A(0.05), epochs: 25, batchSize: 20, patience: 2, seed: 25n }, 30),
        tcase("two layers", "diabetes", "regression", 50, { hiddenLayers: [6, 4], ...A(0.02), epochs: 25, batchSize: 25, patience: 3, seed: 26n }, 25),
        tcase("full batch", "reg_medium", "regression", 40, { hiddenLayers: [6], ...A(0.1), epochs: 40, batchSize: 40, patience: 4, seed: 27n }, 20),
        tcase("min improvement 0.1", "reg_medium", "regression", 40, { hiddenLayers: [6], ...A(0.02), epochs: 30, batchSize: 10, patience: 2, minImprovement: 0.1, seed: 28n }, 20),
        tcase("with L2", "wine", "multiclass", 60, { hiddenLayers: [6], ...A(0.05), epochs: 25, batchSize: 20, patience: 2, l2Penalty: 0.01, seed: 29n }, 30),
      ],
      edge: () => [tcase("patience larger than the budget", "reg_small", "regression", 20, { hiddenLayers: [4], ...A(0.01), epochs: 3, batchSize: 5, patience: 10, seed: 30n }, 10)],
    },
    class_weight: {
      cases: () => [
        cwcase("bin_medium", "balanced"), cwcase("edge_imbalance", "balanced"), cwcase("iris", "balanced"), cwcase("wine", "balanced"), cwcase("multi_medium", { 0: 2, 1: 0.5, 2: 1, 3: 1.5, 4: 0.25 }),
        tcase("balanced, binary", "edge_imbalance", "binary", 60, { hiddenLayers: [5], ...A(), epochs: 4, batchSize: 15, classWeight: "balanced", seed: 31n }),
        tcase("balanced, multiclass", "wine", "multiclass", 60, { hiddenLayers: [6], ...A(), epochs: 4, batchSize: 20, classWeight: "balanced", seed: 32n }),
        tcase("dictionary, multiclass", "iris", "multiclass", 60, { hiddenLayers: [5], ...A(), epochs: 4, batchSize: 12, classWeight: { 0: 3, 1: 1, 2: 0.5 }, seed: 33n }),
        tcase("dictionary, binary, SGD", "bin_medium", "binary", 48, { hiddenLayers: [5], ...S(0.02), epochs: 4, batchSize: 12, classWeight: { 0: 1, 1: 4 }, seed: 34n }),
        tcase("balanced, two layers", "multi_medium", "multiclass", 60, { hiddenLayers: [6, 4], ...A(), epochs: 3, batchSize: 30, classWeight: "balanced", seed: 35n }),
      ],
      edge: () => [cwcase("edge_imbalance", { 0: 1, 1: 1e6 })],
    },
    end_to_end: {
      cases: () => [
        tcase("Adam, regression", "reg_medium", "regression", 60, { hiddenLayers: [8], ...A(), epochs: 6, batchSize: 16, seed: 40n }),
        tcase("SGD momentum, regression", "diabetes", "regression", 60, { hiddenLayers: [6, 4], ...S(0.01), epochs: 6, batchSize: 12, seed: 41n }),
        tcase("Adam, tanh, batch 1", "reg_small", "regression", 25, { hiddenLayers: [5], hiddenActivation: "tanh", ...A(), epochs: 3, batchSize: 1, seed: 42n }),
        tcase("Adam, binary", "breast_cancer", "binary", 80, { hiddenLayers: [6], ...A(), epochs: 5, batchSize: 20, seed: 43n }),
        tcase("Adam, multiclass", "wine", "multiclass", 90, { hiddenLayers: [8], ...A(), epochs: 5, batchSize: 30, seed: 44n }),
        tcase("SGD, multiclass, three layers", "iris", "multiclass", 75, { hiddenLayers: [6, 5, 4], ...S(0.05), epochs: 5, batchSize: 25, seed: 45n }),
        tcase("Adam, sigmoid", "reg_medium", "regression", 40, { hiddenLayers: [6], hiddenActivation: "sigmoid", ...A(), epochs: 5, batchSize: 8, seed: 46n }),
        tcase("Adam, full batch, 20 epochs", "diabetes", "regression", 80, { hiddenLayers: [10], ...A(), epochs: 20, batchSize: 80, seed: 47n }),
        tcase("SGD no momentum, binary", "bin_medium", "binary", 60, { hiddenLayers: [6], ...S(0.1, 0), epochs: 5, batchSize: 15, seed: 48n }),
        tcase("Adam, leaky ReLU, uneven last batch", "reg_medium", "regression", 47, { hiddenLayers: [6], hiddenActivation: "leaky_relu", ...A(), epochs: 4, batchSize: 10, seed: 49n }),
      ],
      edge: () => [tcase("one sample", "reg_small", "regression", 1, { hiddenLayers: [3], ...A(), epochs: 3, batchSize: 1, seed: 50n })],
    },
  },
});
