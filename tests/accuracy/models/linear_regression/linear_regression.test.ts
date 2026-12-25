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
    { name: "collinear columns (minimum-norm solution)", corpus: "edge_collinear", task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
    { name: "fewer rows than features", corpus: "edge_n_lt_p", task: "regression", params: { fitIntercept: true, inference: false }, compare: ["predictions"] },
  ],
  fuzz: { seed: 71769, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: { fitIntercept: r() < 0.7, inference: false }, split: r() < 0.5, compare: ["predictions"] }; } },
});
