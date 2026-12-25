/** correlation_filter against pandas Pearson correlation on the training rows, pairs from the highest |r| (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. Fitted on the training rows (with or without a 70/30 split). */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "correlation_filter",
  reference: "pandas.DataFrame.corr on the training rows; pairs above the threshold from the highest |r|; drop the one less correlated with the target, else the later column",
  corpus: [
    ...[0.3, 0.5, 0.8].flatMap((threshold) => ["diabetes", "wine", "reg_medium"].map((corpus) => {
      const names = Object.keys(corpusData(corpus));
      const target = names[names.length - 1]!;
      return { name: `${corpus}, |r| > ${threshold}, with target`, corpus, columns: names.slice(0, -1), params: { threshold }, roles: { [target]: "target" }, split: threshold === 0.5 };
    })),
    ...[0.3, 0.8].map((threshold) => ({ name: `diabetes, |r| > ${threshold}, no target`, corpus: "diabetes", columns: Object.keys(corpusData("diabetes")).slice(0, -1), params: { threshold } })),
  ],
  edge: [
    { name: "missing values (pairwise correlations)", corpus: "edge_missing", columns: ["a", "b", "c"], params: { threshold: 0.5 } },
    { name: "a constant column (no correlation defined)", corpus: "edge_constant", columns: ["const", "near_const", "x"], params: { threshold: 0.5 } },
    { name: "one training row", data: { a: [1], b: [2] }, columns: ["a", "b"], params: { threshold: 0.5 } },
    { name: "exact collinearity, with target", corpus: "edge_collinear", columns: ["a", "b", "a_plus_b"], params: { threshold: 0.5 }, roles: { y: "target" } },
    { name: "exact collinearity, no target", corpus: "edge_collinear", columns: ["a", "b", "a_plus_b"], params: { threshold: 0.5 } },
    { name: "nothing above the threshold", corpus: "reg_small", columns: ["x1", "x2", "x3", "x4"], params: { threshold: 0.99 } },
  ],
  fuzz: { seed: 7841, count: 120, make: (r) => {
    const n = 8 + Math.floor(r() * 30);
    const a = randomNumbers(r, n, { missing: 0, scale: 1 }) as number[];
    const noise = () => randomNumbers(r, n, { missing: 0, scale: 1 }) as number[];
    const w = r(), e1 = noise(), e2 = noise(), y = noise();
    return { name: "", data: { a, b: a.map((v, i) => w * v + (1 - w) * e1[i]!), c: e2, d: a.map((v, i) => v - 0.5 * e2[i]!), y: a.map((v, i) => v + y[i]!) }, columns: ["a", "b", "c", "d"], params: { threshold: Math.round(r() * 90) / 100 }, ...(r() < 0.5 ? { roles: { y: "target" } } : {}), split: r() < 0.3 };
  } },
});
