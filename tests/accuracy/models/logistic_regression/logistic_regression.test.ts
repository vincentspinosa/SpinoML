/** logistic_regression against the exact optimum of scikit-learn's LogisticRegression objective (Newton; L-BFGS-B + active-set Newton for L1 / elastic net) (Proving scientific accuracy §3.2). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = (extra: Record<string, unknown> = {}) => ({ fitIntercept: true, penalty: "l2", C: 1, l1Ratio: 0.5, classWeight: "none", multiClass: "multinomial", threshold: 0.5, tol: 1e-10, maxIter: 100000, maxIterProx: 200000, ...extra });

modelSuite({
  id: "logistic_regression",
  reference: "exact optimum of sklearn.linear_model.LogisticRegression's objective (Newton; L-BFGS-B + active-set Newton for L1 / elastic net)",
  tol: 1e-6,
  corpus: [
    // L1 / elastic net on the scaled sets; unscaled breast_cancer (feature scales 1e-3 to 4e3) with L2.
    ...["bin_small", "bin_medium", "edge_ties", "edge_duplicates", "breast_cancer"].flatMap((corpus) => (corpus === "breast_cancer" ? [P(), P({ C: 0.1 }), P({ C: 10 })] : [P(), P({ C: 0.1 }), P({ penalty: "l1", C: 0.5 }), P({ penalty: "elasticnet", C: 0.5, l1Ratio: 0.3 })]).map((params, k) => ({ name: `${corpus}, ${params.penalty} C ${params.C}${k === 1 ? ", 70/30 split" : ""}`, corpus, task: "binary" as const, params, split: k === 1, compare: ["proba" as const] }))),
    ...["multi_small", "multi_medium", "iris", "wine"].flatMap((corpus) => [P(), P({ multiClass: "ovr" }), P({ classWeight: "balanced", C: 0.3 })].map((params, k) => ({ name: `${corpus}, ${params.multiClass}${params.classWeight === "balanced" ? ", balanced" : ""} C ${params.C}${k === 0 ? ", 70/30 split" : ""}`, corpus, task: "multiclass" as const, params, split: k === 0, compare: ["proba" as const] }))),
  ],
  edge: [
    { name: "elastic net, l1 ratio 0", corpus: "bin_small", task: "binary", params: P({ penalty: "elasticnet", l1Ratio: 0 }), compare: ["proba", "predictions"] },
    { name: "threshold 0: every row positive", corpus: "bin_small", task: "binary", params: P({ threshold: 0 }), compare: ["predictions"] },
    { name: "threshold 1: positive only at probability 1", corpus: "bin_small", task: "binary", params: P({ threshold: 1 }), compare: ["predictions"] },
    { name: "threshold 0.3", corpus: "bin_small", task: "binary", params: P({ threshold: 0.3 }), compare: ["predictions"] },
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: P(), compare: ["proba", "predictions"] },
    { name: "extreme magnitudes (every feature about 1e150, on a line: not separable)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [8e150, 7e150, 6e150, 5e150, 4e150, 3e150, 2e150, 1e150], y: ["n", "y", "n", "y", "y", "y", "n", "y"] }, task: "binary", params: P(), compare: ["proba", "predictions"], tol: 1e-6 },
    { name: "extreme magnitudes (every feature about 1e-150, on a line: not separable)", data: { a: [1e-150, 2e-150, 3e-150, 4e-150, 5e-150, 6e-150, 7e-150, 8e-150], b: [8e-150, 7e-150, 6e-150, 5e-150, 4e-150, 3e-150, 2e-150, 1e-150], y: ["n", "y", "n", "y", "y", "y", "n", "y"] }, task: "binary", params: P(), compare: ["proba", "predictions"], tol: 1e-6 },
    // digits, multinomial (650 parameters, weakly regularized): the Newton polish ends 4.5e-6 from the exact
    // optimum in probability (scikit-learn's lbfgs: 1.3e-5); compared at 1e-5 (see divergences).
    { name: "ill-conditioned: digits, multinomial L2", corpus: "digits", task: "multiclass", params: P(), compare: ["proba"], tol: 1e-5 },
    { name: "no penalty (well-separated classes kept finite: C irrelevant)", corpus: "iris", task: "multiclass", params: P({ penalty: "none" }), compare: ["proba"] },
    { name: "imbalanced classes, balanced weights", corpus: "edge_imbalance", task: "binary", params: P({ classWeight: "balanced" }), compare: ["proba"] },
    { name: "no intercept", corpus: "bin_small", task: "binary", params: P({ fitIntercept: false }), compare: ["proba"] },
    { name: "L1 with a strong penalty (all coefficients zero)", corpus: "bin_small", task: "binary", params: P({ penalty: "l1", C: 0.001 }), compare: ["proba"] },
  ],
  fuzz: { seed: 77530, count: 30, make: (r) => { const n = 20 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; return { name: "", data: { a, b, y: a.map((v, i) => (i % 4 === 0 ? "u" : i % 4 === 1 ? "v" : v - 0.5 * b[i]! + 2 * (r() - 0.5) > 0 ? "u" : "v")) }, task: "binary", params: P({ C: [0.1, 1, 10][Math.floor(r() * 3)]!, penalty: ["l2", "l2", "l1", "elasticnet"][Math.floor(r() * 4)]! }), split: r() < 0.5, compare: ["proba"] }; } },
});
