/** lasso against sklearn.linear_model.Lasso / LassoCV(cv=KFold) with tol 1e-10 (both converged) (Proving scientific accuracy §3.2). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = (alpha: number, extra: Record<string, unknown> = {}) => ({ alphaSelection: "fixed", alpha, nAlphas: 30, eps: 0.001, cvFolds: 5, fitIntercept: true, tol: 1e-10, maxIter: 100000, selection: "cyclic", positive: false, seed: "0", ...extra });

modelSuite({
  id: "lasso",
  reference: "sklearn.linear_model.Lasso / LassoCV(cv=KFold) with tol 1e-10 (both converged)",
  tol: 1e-7,
  corpus: ["reg_small", "reg_medium", "diabetes", "edge_collinear"].flatMap((corpus) =>
    [P(0.01), P(0.1), P(0.5), P(1, { alphaSelection: "cv" })].map((params, k) => ({ name: `${corpus}, ${params.alphaSelection === "cv" ? "α by 5-fold CV" : "α " + params.alpha}${k === 1 ? ", 70/30 split" : ""}`, corpus, task: "regression" as const, params, split: k === 1, compare: ["predictions" as const] })),
  ),
  edge: [
    { name: "α by 2-fold CV over 2 α (the minimums)", corpus: "diabetes", task: "regression", params: P(1, { alphaSelection: "cv", nAlphas: 2, cvFolds: 2 }), compare: ["predictions"] },
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: P(0.05), compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: P(0.05), compare: ["predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: P(0.05), compare: ["predictions"], tol: 1e-6 },
    { name: "positive coefficients", corpus: "diabetes", task: "regression", params: P(0.05, { positive: true }), compare: ["predictions"] },
    { name: "every coefficient zero (large α)", corpus: "reg_small", task: "regression", params: P(1000), compare: ["predictions"] },
    { name: "no intercept", corpus: "reg_small", task: "regression", params: P(0.1, { fitIntercept: false }), compare: ["predictions"] },
    { name: "more features than rows", corpus: "edge_n_lt_p", task: "regression", params: P(0.05), compare: ["predictions"] },
  ],
  fuzz: { seed: 77510, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: P([0.01, 0.1, 0.5][Math.floor(r() * 3)]!), split: r() < 0.5, compare: ["predictions"] }; } },
});
