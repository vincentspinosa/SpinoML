/** ridge against sklearn.linear_model.Ridge(solver='svd'); α by RidgeCV's efficient leave-one-out, then the SVD solution (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "ridge",
  reference: "sklearn.linear_model.Ridge(solver='svd'); α by RidgeCV's efficient leave-one-out, then the SVD solution",
  corpus: [
    ...["reg_small", "reg_medium", "diabetes"].flatMap((corpus) => [[0.1, "fixed"], [10, "fixed"], [1, "loo"]].flatMap(([alpha, alphaSelection]) => [false, true].map((split) => ({ name: `${corpus}, ${alphaSelection === "loo" ? "α by leave-one-out" : "α " + alpha}${split ? ", 70/30 split" : ""}`, corpus, task: "regression" as const, params: { alphaSelection, alpha, alphas: [0.01, 0.1, 1, 10, 100], fitIntercept: true }, split, compare: ["predictions" as const] })))),
  ],
  edge: [
    { name: "leave-one-out over an empty list of α → refused", corpus: "reg_small", task: "regression", params: { alphaSelection: "loo", alpha: 1, alphas: [], fitIntercept: true }, compare: ["predictions"], refuse: /alpha/i },
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: { alphaSelection: "fixed", alpha: 1, alphas: [1], fitIntercept: true }, compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: { alphaSelection: "fixed", alpha: 1, alphas: [1], fitIntercept: true }, compare: ["predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: { alphaSelection: "fixed", alpha: 1, alphas: [1], fitIntercept: true }, compare: ["predictions"], tol: 1e-6 },
    { name: "collinear columns", corpus: "edge_collinear", task: "regression", params: { alphaSelection: "fixed", alpha: 1, alphas: [1], fitIntercept: true }, compare: ["predictions"] },
    { name: "fewer rows than features, no intercept", corpus: "edge_n_lt_p", task: "regression", params: { alphaSelection: "fixed", alpha: 0.5, alphas: [1], fitIntercept: false }, compare: ["predictions"] },
  ],
  fuzz: { seed: 67904, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: { alphaSelection: r() < 0.5 ? "fixed" : "loo", alpha: [0.01, 1, 100][Math.floor(r() * 3)]!, alphas: [0.01, 0.1, 1, 10], fitIntercept: true }, split: r() < 0.5, compare: ["predictions"] }; } },
});
