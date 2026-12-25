/** variance_threshold against sklearn.feature_selection.VarianceThreshold (population variance on the training rows, exact) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "variance_threshold",
  reference: "sklearn.feature_selection.VarianceThreshold (population variance on the training rows, exact)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 4);
      return [false, true].map((split) => ({ name: `${corpus}${split ? ", 70/30 split" : ""}`, corpus, columns: names, params: { threshold: 0.5 }, split }));
    }),
    ...["reg_small", "wine"].map((corpus) => ({ name: `${corpus}, threshold 0`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 4), params: { threshold: 0 } })),
  ],
  edge: [
    { name: "constant column dropped at threshold 0", corpus: "edge_constant", columns: ["const", "near_const", "x"], params: { threshold: 0 } },
    { name: "variance exactly the threshold is dropped", data: { a: [0, 2, 0, 2], b: [1, 2, 3, 4] }, columns: ["a", "b"], params: { threshold: 1 } },
  ],
  fuzz: { seed: 22725, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { threshold: Math.round(r() * 20) / 4 }, split: r() < 0.5 && n >= 6 }; } },
});
