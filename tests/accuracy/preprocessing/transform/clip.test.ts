/** clip against pandas.DataFrame.clip (empty bound = open) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "clip",
  reference: "pandas.DataFrame.clip (empty bound = open)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => [[0, 1], [null, 2.5], [-1, null]].map(([lower, upper]) => ({ name: `${corpus}, [${lower}, ${upper}]`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { lower, upper } }))),
  ],
  edge: [
    { name: "missing values kept", corpus: "edge_missing", columns: ["a", "b"], params: { lower: -0.5, upper: 0.5 } },
    { name: "bounds equal", data: { a: [1, 2, 3] }, columns: ["a"], params: { lower: 2, upper: 2 } },
  ],
  fuzz: { seed: 20743, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { lower: r() < 0.3 ? null : -Math.round(r() * 10), upper: r() < 0.3 ? null : Math.round(r() * 10) } }; } },
});
