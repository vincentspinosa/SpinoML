/** sequential_select against sklearn.feature_selection.SequentialFeatureSelector (linear regression, unshuffled 5-fold R²) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, selectionProperties, corpusData, randomNumbers } from "../ops.shared";

const REG = ["reg_small", "reg_medium", "diabetes"];
const target = (corpus: string) => Object.keys(corpusData(corpus)).at(-1)!;
const features = (corpus: string) => Object.keys(corpusData(corpus)).slice(0, -1);
const LR = { algorithm: "linear_regression", algorithmParams: "{}", cvFolds: 5, scoring: "auto", tol: 0 };

opSuite({
  op: "sequential_select",
  reference: "sklearn.feature_selection.SequentialFeatureSelector(LinearRegression, cv=KFold(5), scoring R²) on the training rows",
  corpus: [
    ...REG.flatMap((corpus) => [
      { name: `${corpus}, forward, 2 features`, corpus, columns: features(corpus), params: { ...LR, direction: "forward", nFeatures: 2 }, roles: { [target(corpus)]: "target" } },
      { name: `${corpus}, backward, half`, corpus, columns: features(corpus), params: { ...LR, direction: "backward", nFeatures: 0.5 }, roles: { [target(corpus)]: "target" } },
      { name: `${corpus}, forward, automatic (tol 0.01), 70/30 split`, corpus, columns: features(corpus), params: { ...LR, direction: "forward", nFeatures: 0, tol: 0.01 }, roles: { [target(corpus)]: "target" }, split: true },
      { name: `${corpus}, backward, automatic (tol −0.01), 3 folds`, corpus, columns: features(corpus), params: { ...LR, direction: "backward", nFeatures: 0, tol: -0.01, cvFolds: 3 }, roles: { [target(corpus)]: "target" } },
    ]),
  ],
  edge: [
    { name: "2 folds (the minimum)", corpus: "diabetes", columns: features("diabetes"), params: { ...LR, direction: "forward", nFeatures: 2, cvFolds: 2 }, roles: { target: "target" } },
    { name: "scoring r2", corpus: "reg_small", columns: features("reg_small"), params: { ...LR, direction: "forward", nFeatures: 2, scoring: "r2" }, roles: { y: "target" } },
    { name: "logistic regression, scoring roc_auc", data: { ...corpusData("bin_small"), y: corpusData("bin_small").y!.map((v) => (v === 1 ? "yes" : "no")) }, columns: ["x1", "x2", "x3", "x4"], params: { ...LR, algorithm: "logistic_regression", algorithmParams: '{"C":1}', direction: "forward", nFeatures: 2, scoring: "roc_auc", cvFolds: 3 }, roles: { y: "target" } },
    { name: "ridge α 1", corpus: "diabetes", columns: features("diabetes"), params: { ...LR, algorithm: "ridge", algorithmParams: '{"alpha":1}', direction: "forward", nFeatures: 3 }, roles: { target: "target" } },
    { name: "elastic net α 0.05", corpus: "diabetes", columns: features("diabetes"), params: { ...LR, algorithm: "elastic_net", algorithmParams: '{"alpha":0.05,"l1Ratio":0.5}', direction: "forward", nFeatures: 3 }, roles: { target: "target" } },
    { name: "a missing feature value → refused (scikit-learn cannot fit on missing values)", data: { a: [1, 2, null, 4, 5, 6, 7, 8], b: [2, 1, 4, 3, 6, 5, 8, 7], y: [1.5, 2, 3.5, 4, 5.5, 6, 7.5, 8] }, columns: ["a", "b"], params: { ...LR, direction: "forward", nFeatures: 1, cvFolds: 2 }, roles: { y: "target" }, refuse: /missing/i },
    { name: "a constant feature", corpus: "edge_constant", columns: ["const", "x"], params: { ...LR, direction: "forward", nFeatures: 1, cvFolds: 2 }, roles: { y: "target" } },
    { name: "one training row → refused", data: { a: [1], b: [2], y: [3] }, columns: ["a", "b"], params: { ...LR, direction: "forward", nFeatures: 1, cvFolds: 2 }, roles: { y: "target" }, refuse: /row|sample/i },
    { name: "collinear features", corpus: "edge_collinear", columns: ["a", "b", "a_plus_b"], params: { ...LR, direction: "forward", nFeatures: 1 }, roles: { y: "target" } },
  ],
  fuzz: { seed: 8089, count: 40, make: (r) => {
    const n = 30 + Math.floor(r() * 40);
    const cols = Array.from({ length: 5 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]);
    const w = cols.map(() => (r() < 0.4 ? 0 : (r() - 0.5) * 6));
    const y = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5));
    return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, f5: cols[4]!, y }, columns: ["f1", "f2", "f3", "f4", "f5"], params: { ...LR, direction: r() < 0.5 ? "forward" : "backward", nFeatures: 1 + Math.floor(r() * 4) }, roles: { y: "target" } };
  } },
});

selectionProperties("sequential_select", (algorithm) => ({ ...LR, algorithm, direction: "forward", nFeatures: 2, cvFolds: 2 }), { max: 2, exact: true });
