/** elastic_net against sklearn.linear_model.ElasticNet / ElasticNetCV(cv=KFold) with tol 1e-10 (both converged) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

modelSuite({
  id: "elastic_net",
  reference: "sklearn.linear_model.ElasticNet / ElasticNetCV(cv=KFold) with tol 1e-10 (both converged)",
  tol: 1e-7,
  corpus: [
    ...["reg_small", "reg_medium", "diabetes"].flatMap((corpus) => [[0.01, 0.5, "fixed"], [0.1, 0.9, "fixed"], [0.05, 0.2, "fixed"], [1, 0.5, "cv"]].map(([alpha, l1Ratio, alphaSelection], k) => ({ name: `${corpus}, ${alphaSelection === "cv" ? "α by 5-fold CV" : "α " + alpha}, l1 ratio ${l1Ratio}${k === 1 ? ", 70/30 split" : ""}`, corpus, task: "regression" as const, params: { alphaSelection, alpha, nAlphas: 30, eps: 0.001, cvFolds: 5, l1Ratio, fitIntercept: true, tol: 1e-10, maxIter: 100000, selection: "cyclic", positive: false, seed: "0" }, split: k === 1, compare: ["predictions" as const] }))),
  ],
  edge: [
    { name: "positive coefficients", corpus: "diabetes", task: "regression", params: { alphaSelection: "fixed", alpha: 0.01, nAlphas: 10, eps: 0.001, cvFolds: 5, l1Ratio: 0.7, fitIntercept: true, tol: 1e-10, maxIter: 100000, selection: "cyclic", positive: true, seed: "0" }, compare: ["predictions"] },
    { name: "every coefficient zero (large α)", corpus: "reg_small", task: "regression", params: { alphaSelection: "fixed", alpha: 1000, nAlphas: 10, eps: 0.001, cvFolds: 5, l1Ratio: 1, fitIntercept: true, tol: 1e-10, maxIter: 100000, selection: "cyclic", positive: false, seed: "0" }, compare: ["predictions"] },
  ],
  fuzz: { seed: 77490, count: 40, make: (r) => { const n = 12 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 4 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const c = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[]; return { name: "", data: { a, b, c, y: a.map((v, i) => 2 * v - b[i]! + 0.5 * c[i]! * c[i]! + (r() - 0.5)) }, task: "regression", params: { alphaSelection: "fixed", alpha: [0.01, 0.1, 0.5][Math.floor(r() * 3)]!, nAlphas: 10, eps: 0.001, cvFolds: 5, l1Ratio: [0.2, 0.5, 0.9][Math.floor(r() * 3)]!, fitIntercept: true, tol: 1e-10, maxIter: 100000, selection: "cyclic", positive: false, seed: "0" }, split: r() < 0.5, compare: ["predictions"] }; } },
});
