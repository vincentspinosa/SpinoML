/** linear_regression against sklearn.linear_model.LinearRegression (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "linear_regression",
  reference: "sklearn.linear_model.LinearRegression",
  corpus: [
    ...["reg_small", "reg_medium", "diabetes"].flatMap((corpus) => [true, false].flatMap((fitIntercept) => [false, true].map((split) => ({ name: `${corpus}${fitIntercept ? "" : ", no intercept"}${split ? ", 70/30 split" : ""}`, corpus, task: "regression" as const, params: { fitIntercept, inference: false }, split, compare: ["predictions" as const] })))),
  ],
  edge: [
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"], tol: 1e-6 },
    { name: "collinear columns (minimum-norm solution)", corpus: "edge_collinear", task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
    { name: "fewer rows than features", corpus: "edge_n_lt_p", task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
  ],
  fuzz: { seed: 71769, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: { fitIntercept: r() < 0.7, inference: false }, split: r() < 0.5, compare: ["predictions"] }; } },
});
