/** sequential_select against sklearn.feature_selection.SequentialFeatureSelector (linear regression, unshuffled 5-fold R²) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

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
