/** The multiclass classification metrics against scikit-learn (Proving scientific accuracy §3.6). */
import { classificationCases, classifierInput, metricSuite, type MCase } from "./supervised.shared";

const multi = (name: string, yTrue: number[], proba: number[][], k: number, params?: MCase["params"]): MCase => ({
  name,
  input: { task: "multiclass", yTrue, yPred: proba.map((p) => p.indexOf(Math.max(...p))), proba: proba.flat(), k },
  params,
});

metricSuite({
  url: import.meta.url,
  task: "multiclass",
  seed: 51,
  fuzzCount: 200,
  corpus: () => ["multi_small", "multi_medium", "iris", "wine", "digits", "multi_small"].flatMap((c, i) => classificationCases(c, 300 + 10 * i)),
  edge: () => [
    multi("one row", [1], [[0.2, 0.5, 0.3]], 3),
    multi("one class in y", [2, 2, 2, 2], [[0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.5, 0.2, 0.3], [0.2, 0.2, 0.6]], 3),
    multi("probabilities 1e-300 (log loss clipping)", [0, 1, 2], [[1e-300, 1 - 2e-300, 1e-300], [1e-300, 1e-300, 1 - 2e-300], [1 - 2e-300, 1e-300, 1e-300]], 3),
    multi("perfect predictions", [0, 1, 2, 0, 1, 2], [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]], 3),
    multi("a class absent from y", [0, 0, 2, 2, 0, 2], [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2]], 3),
    multi("uniform probabilities (every tie)", [0, 1, 2, 3, 1], Array.from({ length: 5 }, () => [0.25, 0.25, 0.25, 0.25]), 4, { top_k_accuracy: { k: 2 } }),
    multi("ties between two top classes", [1, 2, 0, 2], [[0.4, 0.4, 0.2], [0.1, 0.45, 0.45], [0.3, 0.3, 0.4], [0.45, 0.1, 0.45]], 3, { top_k_accuracy: { k: 1 } }),
    multi("k = number of classes (top-k = 1)", [0, 1, 2, 1], [[0.2, 0.5, 0.3], [0.6, 0.3, 0.1], [0.3, 0.3, 0.4], [0.1, 0.1, 0.8]], 3, { top_k_accuracy: { k: 3 } }),
    multi("one row per class", [0, 1, 2], [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.5, 0.1, 0.4]], 3),
  ],
  fuzz: (r) => {
    const k = 3 + Math.floor(r() * 5);
    const n = k + Math.floor(r() * 60);
    const y = Array.from({ length: n }, (_, i) => (i < k && r() < 0.8 ? i : Math.floor(r() * k)));
    return { name: "", input: classifierInput(y, k, r, 2.5 * r()), params: { top_k_accuracy: { k: 1 + Math.floor(r() * (k - 1)) }, ece: { nBins: 1 + Math.floor(r() * 15) }, mce: { nBins: 1 + Math.floor(r() * 15) } } };
  },
});
