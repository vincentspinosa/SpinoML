/** rfe against sklearn.feature_selection.RFE(LinearRegression / Lasso, n_features_to_select, step) on the training rows (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, selectionProperties, corpusData, randomNumbers, randomTexts } from "../ops.shared";

opSuite({
  op: "rfe",
  reference: "sklearn.feature_selection.RFE(LinearRegression / Lasso, n_features_to_select, step) on the training rows",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "reg_medium", "diabetes"].flatMap((corpus) => { const names = Object.keys(corpusData(corpus)); return [
      { name: `${corpus}, linear regression, 2 features`, corpus, columns: names.slice(0, -1), params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 2, step: 1 }, roles: { [names.at(-1)!]: "target" } },
      { name: `${corpus}, linear regression, half, step 2, 70/30 split`, corpus, columns: names.slice(0, -1), params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 0.5, step: 2 }, roles: { [names.at(-1)!]: "target" }, split: true },
      { name: `${corpus}, lasso α 0.05, 3 features, step 0.3`, corpus, columns: names.slice(0, -1), params: { algorithm: "lasso", algorithmParams: '{"alpha":0.05}', nFeatures: 3, step: 0.3 }, roles: { [names.at(-1)!]: "target" } },
    ]; }),
  ],
  edge: [
    { name: "diabetes, ridge α 1, 3 features", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: { algorithm: "ridge", algorithmParams: '{"alpha":1}', nFeatures: 3, step: 1 }, roles: { target: "target" } },
    { name: "diabetes, elastic net α 0.05, l1 ratio 0.5, 3 features", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: { algorithm: "elastic_net", algorithmParams: '{"alpha":0.05,"l1Ratio":0.5}', nFeatures: 3, step: 1 }, roles: { target: "target" } },
    { name: "a missing feature value → refused (scikit-learn cannot fit on missing values)", data: { a: [1, 2, null, 4, 5, 6, 7, 8], b: [2, 1, 4, 3, 6, 5, 8, 7], y: [1.5, 2, 3.5, 4, 5.5, 6, 7.5, 8] }, columns: ["a", "b"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1, step: 1 }, roles: { y: "target" }, refuse: /missing/i },
    { name: "a constant feature", corpus: "edge_constant", columns: ["const", "x"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1, step: 1 }, roles: { y: "target" } },
    { name: "one training row (minimum-norm least squares: every coefficient 0)", data: { a: [1], b: [2], y: [3] }, columns: ["a", "b"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1, step: 1 }, roles: { y: "target" } },
    { name: "one feature kept, the rest removed one at a time", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1, step: 1 }, roles: { target: "target" } },
  ],
  fuzz: { seed: 58634, count: 40, make: (r) => { const n = 20 + Math.floor(r() * 40); const cols = Array.from({ length: 5 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]); const w = cols.map(() => (r() < 0.4 ? 0 : (r() - 0.5) * 6)); const y = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5)); return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, f5: cols[4]!, y }, columns: ["f1", "f2", "f3", "f4", "f5"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1 + Math.floor(r() * 4), step: 1 }, roles: { y: "target" } }; } },
});

selectionProperties("rfe", (algorithm) => ({ algorithm, algorithmParams: "{}", nFeatures: 2, step: 1 }), { max: 2, exact: true, importances: true });
