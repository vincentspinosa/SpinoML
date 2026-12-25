/** rfecv against sklearn.feature_selection.RFECV(LinearRegression / Lasso / LogisticRegression, step, min_features_to_select, unshuffled K-fold, scoring) on the training rows (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, selectionProperties, corpusData, randomNumbers } from "../ops.shared";

const P = (extra: Record<string, unknown> = {}) => ({ algorithm: "linear_regression", algorithmParams: "{}", step: 1, minFeatures: 1, cvFolds: 5, scoring: "auto", ...extra });

opSuite({
  op: "rfecv",
  reference: "sklearn.feature_selection.RFECV(LinearRegression / Lasso / LogisticRegression, step, min_features_to_select, unshuffled K-fold, scoring) on the training rows",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "reg_medium", "diabetes", "edge_collinear"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)); const roles = { [names.at(-1)!]: "target" }; const columns = names.slice(0, -1); return [
      { name: `${corpus}, linear regression, R², 5 folds`, corpus, columns, params: P(), roles },
      { name: `${corpus}, linear regression, MAE, 3 folds, step 2, 70/30 split`, corpus, columns, params: P({ scoring: "neg_mean_absolute_error", cvFolds: 3, step: 2 }), roles, split: true },
      { name: `${corpus}, lasso α 0.05, RMSE, at least 2 features`, corpus, columns, params: P({ algorithm: "lasso", algorithmParams: '{"alpha":0.05}', scoring: "neg_root_mean_squared_error", minFeatures: 2 }), roles },
    ]; }),
  ],
  edge: [
    { name: "2 folds (the minimum)", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: P({ cvFolds: 2 }), roles: { target: "target" } },
    { name: "scoring r2", corpus: "reg_medium", columns: ["x1", "x2", "x3", "x4", "x5"], params: P({ scoring: "r2" }), roles: { y: "target" } },
    { name: "logistic regression, scoring roc_auc", data: { ...corpusData("bin_small"), y: corpusData("bin_small").y!.map((v) => (v === 1 ? "yes" : "no")) }, columns: ["x1", "x2", "x3", "x4"], params: P({ algorithm: "logistic_regression", algorithmParams: '{"C":1}', scoring: "roc_auc", cvFolds: 3 }), roles: { y: "target" } },
    { name: "ridge α 1", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: P({ algorithm: "ridge", algorithmParams: '{"alpha":1}' }), roles: { target: "target" } },
    { name: "elastic net α 0.05", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: P({ algorithm: "elastic_net", algorithmParams: '{"alpha":0.05,"l1Ratio":0.5}' }), roles: { target: "target" } },
    { name: "a missing feature value → refused (scikit-learn cannot fit on missing values)", data: { a: [1, 2, null, 4, 5, 6, 7, 8], b: [2, 1, 4, 3, 6, 5, 8, 7], y: [1.5, 2, 3.5, 4, 5.5, 6, 7.5, 8] }, columns: ["a", "b"], params: P({ cvFolds: 2 }), roles: { y: "target" }, refuse: /missing/i },
    { name: "a constant feature", corpus: "edge_constant", columns: ["const", "x"], params: P({ cvFolds: 2 }), roles: { y: "target" } },
    { name: "one training row → refused", data: { a: [1], b: [2], y: [3] }, columns: ["a", "b"], params: P({ cvFolds: 2 }), roles: { y: "target" }, refuse: /row|sample/i },
    { name: "at least every feature (nothing removed)", corpus: "reg_small", columns: ["x1", "x2", "x3", "x4"], params: P({ minFeatures: 4 }), roles: { y: "target" } },
    { name: "fractional step 0.3 on diabetes", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: P({ step: 0.3 }), roles: { target: "target" } },
  ],
  fuzz: { seed: 58654, count: 30, make: (r) => {
    const n = 30 + Math.floor(r() * 40);
    const cols = Array.from({ length: 5 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]);
    const w = cols.map(() => (r() < 0.4 ? 0 : (r() - 0.5) * 6));
    const lin = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5));
    const classify = r() < 0.4;
    const y = classify ? lin.map((v, i) => (i % 5 === 0 ? "a" : i % 5 === 1 ? "b" : v > 0 ? "a" : "b")) : lin;
    return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, f5: cols[4]!, y }, columns: ["f1", "f2", "f3", "f4", "f5"], params: classify ? P({ algorithm: "logistic_regression", algorithmParams: '{"C":1}', cvFolds: 3, scoring: ["auto", "balanced_accuracy", "neg_log_loss"][Math.floor(r() * 3)]! }) : P({ cvFolds: 3 + Math.floor(r() * 3), scoring: ["auto", "neg_mean_absolute_error"][Math.floor(r() * 2)]! }), roles: { y: "target" }, ...(classify ? { types: { y: "Text" as const } } : {}) };
  } },
});

selectionProperties("rfecv", (algorithm) => P({ algorithm, cvFolds: 2 }), { max: 4, exact: false, importances: true });
