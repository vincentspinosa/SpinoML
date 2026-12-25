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
    { name: "positive coefficients", corpus: "diabetes", task: "regression", params: P(0.05, { positive: true }), compare: ["predictions"] },
    { name: "every coefficient zero (large α)", corpus: "reg_small", task: "regression", params: P(1000), compare: ["predictions"] },
    { name: "no intercept", corpus: "reg_small", task: "regression", params: P(0.1, { fitIntercept: false }), compare: ["predictions"] },
    { name: "more features than rows", corpus: "edge_n_lt_p", task: "regression", params: P(0.05), compare: ["predictions"] },
  ],
  fuzz: { seed: 77510, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: P([0.01, 0.1, 0.5][Math.floor(r() * 3)]!), split: r() < 0.5, compare: ["predictions"] }; } },
});
