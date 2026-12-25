/** svr against sklearn.svm.SVR (libsvm SMO) / LinearSVR (liblinear), both converged (tol 1e-10) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { solver: "smo", kernel: "rbf", C: 1, epsilon: 0.1, gamma: "scale", gammaValue: 0.1, degree: 3, coef0: 0, shrinking: true, tol: 1e-10, maxIter: null, fitIntercept: true, seed: "0" };

modelSuite({
  id: "svr",
  reference: "sklearn.svm.SVR (libsvm SMO) / LinearSVR (liblinear), both converged (tol 1e-10)",
  tol: 1e-6,
  corpus: [
    ...[["reg_small"], ["reg_medium"], ["diabetes"]].flatMap(([corpus]) => ([["rbf, γ scale", { kernel: "rbf" }], ["rbf, γ auto, C 10", { kernel: "rbf", gamma: "auto", C: 10 }], ["linear, C 0.1", { kernel: "linear", C: 0.1 }], ["poly 3, coef0 1", { kernel: "poly", coef0: 1, gamma: "value", gammaValue: 0.2 }], ["sigmoid", { kernel: "sigmoid", gamma: "value", gammaValue: 0.05, coef0: -1 }], ["liblinear", { solver: "liblinear", maxIter: 1000000 }]] as Array<[string, Record<string, unknown>]>).map(([label, v]) => ({ name: `${corpus}${corpus === "reg_medium" ? " (first 400 rows, x1–x3)" : ""}, ${label}`, ...(corpus === "reg_medium" ? { data: Object.fromEntries(["x1", "x2", "x3", "y"].map((c) => [c, corpusTable("reg_medium")[c]!.slice(0, 400)])) } : { corpus: corpus! }), task: "regression" as const, params: { ...P, ...v, ...(v.solver === "liblinear" ? { epsilon: 0 } : {}), ...(corpus === "reg_medium" && v.kernel === "poly" ? { gammaValue: 0.0005 } : {}) }, split: true, compare: ["predictions" as const] }))),
  ],
  edge: [
    { name: "polynomial kernel of degree 1", corpus: "reg_small", task: "regression", params: { ...P, kernel: "poly", degree: 1, coef0: 1 }, compare: ["predictions"] },
    { name: "polynomial kernel of degree 2", corpus: "reg_small", task: "regression", params: { ...P, kernel: "poly", degree: 2, coef0: 1 }, compare: ["predictions"] },
    { name: "a constant feature", corpus: "edge_constant", features: ["const", "x"], target: "y", task: "regression", params: P, compare: ["predictions"] },
    { name: "one training row", data: { a: [2], b: [5], y: [3] }, task: "regression", params: P, compare: ["predictions"] },
    { name: "extreme magnitudes (1e±150)", data: { a: [1e150, 2e150, 3e150, 4e150, 5e150, 6e150, 7e150, 8e150], b: [3e-150, 1e-150, 4e-150, 1e-150, 5e-150, 9e-150, 2e-150, 6e-150], y: [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1] }, task: "regression", params: P, compare: ["predictions"], tol: 1e-6 },
    { name: "ε larger than every error", data: { a: [1, 2, 3, 4, 5], y: [1, 1.1, 0.9, 1, 1.05] }, task: "regression", params: { ...P, epsilon: 1 }, compare: ["predictions"] },
  ],
  fuzz: { seed: 64763, count: 20, make: (r) => { const n = 20 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0, scale: 2 }) as number[], y: a.map((v) => Math.sin(v) + 0.1 * r()) }, task: "regression", params: { ...P, kernel: ["rbf", "linear", "poly"][Math.floor(r() * 3)]!, C: [0.5, 1, 4][Math.floor(r() * 3)]!, epsilon: 0.05 }, split: true, compare: ["predictions"] }; } },
});
