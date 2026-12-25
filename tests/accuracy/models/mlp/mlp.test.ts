/** mlp against its convex case against closed-form or convex optima: no hidden layer, full-batch L-BFGS to convergence = ridge regression (α = n·l2Penalty) or (multinomial) logistic regression (C = 1 / (2n·l2Penalty)), within L-BFGS's own stopping tolerances (PyTorch's: gradient 1e-7, loss change 1e-9; tolerance 1e-4); networks with hidden layers are compared with PyTorch in the MLP suites (A2 / A3) (Proving scientific accuracy §3.3). Harness: ../models.shared.ts; reference: reference/models/algos.py. */
import { modelSuite, corpusTable } from "../models.shared";
import { randomNumbers } from "../../preprocessing/ops.shared";

const P = { hiddenLayers: [] as number[], optimizer: "lbfgs", epochs: 5000, batchSize: 100000, learningRate: 1, l2Penalty: 0.01, loss: "mse", earlyStopping: false, shuffle: false, seed: "0" };

modelSuite({
  id: "mlp",
  reference: "its convex case against closed-form or convex optima: no hidden layer, full-batch L-BFGS to convergence = ridge regression (α = n·l2Penalty) or (multinomial) logistic regression (C = 1 / (2n·l2Penalty)), within L-BFGS's own stopping tolerances (PyTorch's: gradient 1e-7, loss change 1e-9; tolerance 1e-4); networks with hidden layers are compared with PyTorch in the MLP suites (A2 / A3)",
  tol: 1e-4,
  corpus: [
    ...[["reg_small", "regression"], ["reg_medium", "regression"], ["diabetes", "regression"]].flatMap(([corpus, task]) => [0, 0.001, 0.05].map((l2Penalty) => ({ name: `${corpus}, linear, L2 ${l2Penalty}`, corpus: corpus!, task: task as never, params: { ...P, l2Penalty }, split: true, compare: ["predictions" as const] }))),
    ...[["bin_small", "binary"], ["bin_medium", "binary"], ["multi_small", "multiclass"], ["clusters", "multiclass"]].flatMap(([corpus, task]) => [0.001, 0.05].map((l2Penalty) => ({ name: `${corpus}, softmax / sigmoid, L2 ${l2Penalty}`, corpus: corpus!, task: task as never, params: { ...P, l2Penalty }, split: true, compare: ["proba" as const] }))),
  ],
  edge: [
    { name: "one feature", corpus: "reg_small", task: "regression", features: ["x1"], params: P, compare: ["predictions"] },
  ],
  fuzz: { seed: 75334, count: 20, make: (r) => { const n = 20 + Math.floor(r() * 40); const a = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; const b = randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]; return { name: "", data: { a, b, y: a.map((v, i) => 2 * v - b[i]! + r()) }, task: "regression", params: { ...P, l2Penalty: [0, 0.01, 0.1][Math.floor(r() * 3)]! }, split: r() < 0.5, compare: ["predictions"] }; } },
});
