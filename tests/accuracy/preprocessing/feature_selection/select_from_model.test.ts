/** select_from_model against sklearn.feature_selection.SelectFromModel (linear models) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, selectionProperties, corpusData, randomNumbers } from "../ops.shared";

const REG = ["reg_small", "reg_medium", "diabetes"];
const target = (corpus: string) => Object.keys(corpusData(corpus)).at(-1)!;
const features = (corpus: string) => Object.keys(corpusData(corpus)).slice(0, -1);

opSuite({
  op: "select_from_model",
  reference: "sklearn.feature_selection.SelectFromModel with LinearRegression / Lasso on the training rows (|coefficient| importances)",
  corpus: [
    ...REG.flatMap((corpus) => [
      { name: `${corpus}, linear regression, mean`, corpus, columns: features(corpus), params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "mean", maxFeatures: 0 }, roles: { [target(corpus)]: "target" } },
      { name: `${corpus}, linear regression, median, 70/30 split`, corpus, columns: features(corpus), params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "median", maxFeatures: 0 }, roles: { [target(corpus)]: "target" }, split: true },
      { name: `${corpus}, linear regression, 1.5*mean, at most 2`, corpus, columns: features(corpus), params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "1.5*mean", maxFeatures: 2 }, roles: { [target(corpus)]: "target" } },
      { name: `${corpus}, lasso α 0.1, auto (1e-5)`, corpus, columns: features(corpus), params: { algorithm: "lasso", algorithmParams: '{"alpha":0.1}', threshold: "auto", maxFeatures: 0 }, roles: { [target(corpus)]: "target" } },
    ]),
  ],
  edge: [
    { name: "ridge α 1, mean", corpus: "diabetes", columns: features("diabetes"), params: { algorithm: "ridge", algorithmParams: '{"alpha":1}', threshold: "mean", maxFeatures: 0 }, roles: { target: "target" } },
    { name: "elastic net α 0.05, auto", corpus: "diabetes", columns: features("diabetes"), params: { algorithm: "elastic_net", algorithmParams: '{"alpha":0.05,"l1Ratio":0.5}', threshold: "auto", maxFeatures: 0 }, roles: { target: "target" } },
    { name: "a missing feature value → refused (scikit-learn cannot fit on missing values)", data: { a: [1, 2, null, 4, 5, 6, 7, 8], b: [2, 1, 4, 3, 6, 5, 8, 7], y: [1.5, 2, 3.5, 4, 5.5, 6, 7.5, 8] }, columns: ["a", "b"], params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "mean", maxFeatures: 0 }, roles: { y: "target" }, refuse: /missing/i },
    { name: "a constant feature", corpus: "edge_constant", columns: ["const", "x"], params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "mean", maxFeatures: 0 }, roles: { y: "target" } },
    { name: "one training row (minimum-norm least squares: every coefficient 0)", data: { a: [1], b: [2], y: [3] }, columns: ["a", "b"], params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "mean", maxFeatures: 0 }, roles: { y: "target" } },
    { name: "numeric threshold 0.5", corpus: "reg_small", columns: features("reg_small"), params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: "0.5", maxFeatures: 0 }, roles: { y: "target" } },
    { name: "fewer rows than features (minimum-norm least squares)", corpus: "edge_n_lt_p", columns: features("edge_n_lt_p"), params: { algorithm: "lasso", algorithmParams: '{"alpha":0.05}', threshold: "auto", maxFeatures: 0 }, roles: { y: "target" } },
  ],
  fuzz: { seed: 7963, count: 60, make: (r) => {
    const n = 20 + Math.floor(r() * 40);
    const cols = Array.from({ length: 5 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]);
    const w = cols.map(() => (r() < 0.4 ? 0 : (r() - 0.5) * 6));
    const y = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5));
    return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, f5: cols[4]!, y }, columns: ["f1", "f2", "f3", "f4", "f5"], params: { algorithm: "linear_regression", algorithmParams: "{}", threshold: r() < 0.5 ? "mean" : "median", maxFeatures: 0 }, roles: { y: "target" }, split: r() < 0.3 };
  } },
});

selectionProperties("select_from_model", (algorithm) => ({ algorithm, algorithmParams: "{}", threshold: "mean", maxFeatures: 0 }), { max: 4, exact: false, importances: true });
