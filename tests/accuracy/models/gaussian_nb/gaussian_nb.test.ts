/** gaussian_nb against sklearn.naive_bayes.GaussianNB (Proving scientific accuracy §3.1). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = (extra: Record<string, unknown> = {}) => ({ varSmoothing: 1e-9, priors: null, ...extra });

modelSuite({
  id: "gaussian_nb",
  reference: "sklearn.naive_bayes.GaussianNB",
  tol: 1e-9,
  corpus: [
    ...["bin_small", "bin_medium", "breast_cancer", "edge_ties", "edge_duplicates"].map((corpus, k) => ({ name: `${corpus}${k % 2 ? ", 70/30 split" : ""}`, corpus, task: "binary" as const, params: P(), split: k % 2 === 1, compare: ["proba" as const, "predictions" as const] })),
    ...["multi_small", "multi_medium", "iris", "wine", "digits"].map((corpus, k) => ({ name: `${corpus}${k % 2 ? ", 70/30 split" : ""}`, corpus, task: "multiclass" as const, params: P(), split: k % 2 === 1, compare: ["proba" as const, "predictions" as const] })),
    { name: "wine, var smoothing 1e-3", corpus: "wine", task: "multiclass", params: P({ varSmoothing: 1e-3 }), compare: ["proba", "predictions"] },
  ],
  edge: [
    { name: "given priors", corpus: "iris", task: "multiclass", params: P({ priors: [0.5, 0.3, 0.2] }), compare: ["proba", "predictions"] },
    { name: "imbalanced classes", corpus: "edge_imbalance", task: "binary", params: P(), compare: ["proba", "predictions"] },
    { name: "a constant feature within a class (variance from smoothing only)", data: { a: [1, 1, 1, 2, 3, 4], b: [0.5, 0.7, 0.1, 0.9, 0.3, 0.2], y: ["u", "u", "u", "v", "v", "v"] }, task: "binary", params: P(), compare: ["proba", "predictions"] },
  ],
  fuzz: { seed: 77550, count: 40, make: (r) => { const n = 10 + Math.floor(r() * 50); const a = randomNumbers(r, n, { missing: 0, scale: 3 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, y: a.map((v, i) => ["u", "v", "w"][i % 3 === 0 ? 0 : i % 3 === 1 ? 1 : v + b[i]! > 0 ? 2 : 0]!) }, task: "multiclass", params: P({ varSmoothing: [1e-9, 1e-6, 1e-2][Math.floor(r() * 3)]! }), split: r() < 0.5, compare: ["proba", "predictions"] }; } },
});
