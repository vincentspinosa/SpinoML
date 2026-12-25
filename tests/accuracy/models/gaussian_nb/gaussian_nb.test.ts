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
    { name: "no smoothing (var_smoothing 0)", corpus: "iris", task: "multiclass", params: P({ varSmoothing: 0 }), compare: ["proba", "predictions"] },
    { name: "no smoothing and a feature constant within a class → refused (variance 0)", data: { a: [1, 1, 1, 2, 3, 4], b: [0.1, 0.5, 0.2, 1.4, 1.1, 1.9], y: ["p", "p", "p", "q", "q", "q"] }, task: "binary", params: P({ varSmoothing: 0 }), compare: ["predictions"], refuse: /variance|smoothing/i },
    { name: "an empty list of priors → refused", corpus: "iris", task: "multiclass", params: P({ priors: [] }), compare: ["predictions"], refuse: /prior/i },
    { name: "a constant feature", data: { const: [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], x: [0.1, 1.2, -0.4, 2.2, 0.3, -1.1, 1.9, 2.5], y: ["n", "y", "n", "y", "n", "n", "y", "y"] }, task: "binary", params: P(), compare: ["proba", "predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: ["n", "n", "n", "y", "n", "y", "y", "y"] }, task: "binary", params: P(), compare: ["proba", "predictions"], tol: 1e-6 },
    { name: "given priors", corpus: "iris", task: "multiclass", params: P({ priors: [0.5, 0.3, 0.2] }), compare: ["proba", "predictions"] },
    { name: "imbalanced classes", corpus: "edge_imbalance", task: "binary", params: P(), compare: ["proba", "predictions"] },
    { name: "a constant feature within a class (variance from smoothing only)", data: { a: [1, 1, 1, 2, 3, 4], b: [0.5, 0.7, 0.1, 0.9, 0.3, 0.2], y: ["u", "u", "u", "v", "v", "v"] }, task: "binary", params: P(), compare: ["proba", "predictions"] },
  ],
  fuzz: { seed: 77550, count: 40, make: (r) => { const n = 10 + Math.floor(r() * 50); const a = randomNumbers(r, n, { missing: 0, scale: 3 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, y: a.map((v, i) => ["u", "v", "w"][i % 3 === 0 ? 0 : i % 3 === 1 ? 1 : v + b[i]! > 0 ? 2 : 0]!) }, task: "multiclass", params: P({ varSmoothing: [1e-9, 1e-6, 1e-2][Math.floor(r() * 3)]! }), split: r() < 0.5, compare: ["proba", "predictions"] }; } },
});
