/** rfe against sklearn.feature_selection.RFE(LinearRegression / Lasso, n_features_to_select, step) on the training rows (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers, randomTexts } from "../ops.shared";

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
    { name: "one feature kept, the rest removed one at a time", corpus: "diabetes", columns: ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1, step: 1 }, roles: { target: "target" } },
  ],
  fuzz: { seed: 58634, count: 40, make: (r) => { const n = 20 + Math.floor(r() * 40); const cols = Array.from({ length: 5 }, () => randomNumbers(r, n, { missing: 0, scale: 2 }) as number[]); const w = cols.map(() => (r() < 0.4 ? 0 : (r() - 0.5) * 6)); const y = Array.from({ length: n }, (_, i) => cols.reduce((s, c, k) => s + w[k]! * c[i]!, 0) + (r() - 0.5)); return { name: "", data: { f1: cols[0]!, f2: cols[1]!, f3: cols[2]!, f4: cols[3]!, f5: cols[4]!, y }, columns: ["f1", "f2", "f3", "f4", "f5"], params: { algorithm: "linear_regression", algorithmParams: "{}", nFeatures: 1 + Math.floor(r() * 4), step: 1 }, roles: { y: "target" } }; } },
});
