/** The binary classification metrics against scikit-learn (Proving scientific accuracy §3.6). */
import { classificationCases, classIds, classifierInput, metricSuite, type MCase } from "./supervised.shared";

const bin = (name: string, yTrue: number[], p1: number[], yPred?: number[]): MCase => ({
  name,
  input: { task: "binary", yTrue, yPred: yPred ?? p1.map((p) => (p > 0.5 ? 1 : 0)), proba: p1.flatMap((p) => [1 - p, p]), k: 2 },
});

metricSuite({
  url: import.meta.url,
  task: "binary",
  seed: 41,
  fuzzCount: 200,
  corpus: () => ["bin_small", "bin_medium", "breast_cancer", "edge_ties", "edge_duplicates", "edge_imbalance"].flatMap((c, i) => classificationCases(c, 200 + 10 * i)),
  edge: () => {
    const single = classIds("edge_single_class").y;
    return [
    bin("one row", [1], [0.7]),
    bin("probabilities 1e-300 from 0 and 1 (log loss clipping)", [0, 1, 0, 1], [1e-300, 1 - 1e-16, 1 - 1e-16, 1e-300]),
      { ...bin("one class in y (edge_single_class)", single, single.map((_, i) => 0.1 + 0.8 * ((i * 7) % 10) / 10)), corpus: "edge_single_class" },
      bin("perfect predictions", [0, 1, 0, 1, 1, 0], [0.1, 0.9, 0.2, 0.8, 0.7, 0.3]),
      bin("every prediction wrong", [0, 1, 0, 1, 1, 0], [0.9, 0.1, 0.8, 0.2, 0.3, 0.7]),
      bin("every row predicted 0 (precision 0/0)", [0, 1, 0, 1, 0, 0], [0.1, 0.2, 0.3, 0.4, 0.2, 0.1]),
      bin("every score tied", [0, 1, 0, 1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0, 0, 0, 0, 0, 0, 0]),
      bin("probabilities exactly 0 and 1", [0, 1, 0, 1, 1], [0, 1, 1, 0, 1]),
      bin("confidences on bin edges", [0, 1, 1, 0, 1, 0, 1, 1], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1, 0.6]),
      bin("two rows", [0, 1], [0.4, 0.6]),
    ];
  },
  fuzz: (r) => {
    const n = 2 + Math.floor(r() * 60);
    const y = Array.from({ length: n }, (_, i) => (i < 2 ? i : r() < 0.2 + 0.6 * r() ? 1 : 0));
    const inp = classifierInput(y, 2, r, 2 * r(), r() < 0.3 ? 0.1 : undefined);
    return { name: "", input: inp, params: { ece: { nBins: 1 + Math.floor(r() * 15) }, mce: { nBins: 1 + Math.floor(r() * 15) } } };
  },
});
