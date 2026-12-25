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
    { name: "collinear columns", corpus: "edge_collinear", task: "regression", params: { alphaSelection: "fixed", alpha: 1, alphas: [1], fitIntercept: true }, compare: ["predictions"] },
    { name: "fewer rows than features, no intercept", corpus: "edge_n_lt_p", task: "regression", params: { alphaSelection: "fixed", alpha: 0.5, alphas: [1], fitIntercept: false }, compare: ["predictions"] },
  ],
  fuzz: { seed: 67904, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: { alphaSelection: r() < 0.5 ? "fixed" : "loo", alpha: [0.01, 1, 100][Math.floor(r() * 3)]!, alphas: [0.01, 0.1, 1, 10], fitIntercept: true }, split: r() < 0.5, compare: ["predictions"] }; } },
});
