/** svc against sklearn.svm.SVC (libsvm SMO) / LinearSVC (liblinear), both converged (tol 1e-10): predictions and decision values (one-vs-rest) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { solver: "smo", kernel: "rbf", C: 1, gamma: "scale", gammaValue: 0.1, degree: 3, coef0: 0, shrinking: true, tol: 1e-10, maxIter: null, fitIntercept: true, probability: false, decisionFunctionShape: "ovr", classWeight: "none", loss: "squared_hinge", seed: "0" };

modelSuite({
  id: "svc",
  reference: "sklearn.svm.SVC (libsvm SMO) / LinearSVC (liblinear), both converged (tol 1e-10): predictions and decision values (one-vs-rest)",
  tol: 1e-6,
  corpus: [
    ...[["bin_medium", "binary"], ["bin_small", "binary"], ["clusters", "multiclass"]].flatMap(([corpus, task]) => ([["rbf, γ scale", { kernel: "rbf" }], ["rbf, γ auto, C 10", { kernel: "rbf", gamma: "auto", C: 10 }], ["linear, C 0.1", { kernel: "linear", C: 0.1 }], ["poly 3, coef0 1", { kernel: "poly", coef0: 1, gamma: "value", gammaValue: 0.2 }], ["sigmoid", { kernel: "sigmoid", gamma: "value", gammaValue: 0.05, coef0: -1 }], ["liblinear", { solver: "liblinear", maxIter: 1000000 }]] as Array<[string, Record<string, unknown>]>).map(([label, v]) => ({ name: `${corpus}, ${label}`, corpus: corpus!, task: task as never, params: { ...P, ...v }, split: true, compare: ["predictions" as const, "decision" as const] }))),
  ],
  edge: [
    { name: "one-vs-one decision, balanced weights", corpus: "multi_small", task: "multiclass", params: { ...P, decisionFunctionShape: "ovo", classWeight: "balanced" }, compare: ["predictions", "decision"] },
    { name: "liblinear, hinge loss", corpus: "bin_small", task: "binary", params: { ...P, solver: "liblinear", loss: "hinge", maxIter: 1000000 }, compare: ["predictions", "decision"] },
  ],
  fuzz: { seed: 68041, count: 20, make: (r) => { const n = 20 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; return { name: "", data: { a, b: randomNumbers(r, n, { missing: 0, scale: 2 }) as number[], y: a.map((v, i) => (i % 3 === 0 ? "u" : i % 3 === 1 ? "v" : v + r() > 0 ? "u" : "v")) }, task: "binary", params: { ...P, kernel: ["rbf", "linear", "poly"][Math.floor(r() * 3)]!, C: [0.5, 1, 4][Math.floor(r() * 3)]! }, split: true, compare: ["predictions", "decision"] }; } },
});
