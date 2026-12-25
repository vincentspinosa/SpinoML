/** polynomial_features against sklearn.preprocessing.PolynomialFeatures(include_bias=False) order; exact products (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "polynomial_features",
  reference: "sklearn.preprocessing.PolynomialFeatures(include_bias=False) order; exact products",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => [[2, false], [3, false], [2, true], [3, true]].map(([degree, interactionOnly]) => ({ name: `${corpus}, degree ${degree}${interactionOnly ? ", interactions only" : ""}`, corpus, columns: Object.keys(corpusData(corpus)).slice(0, 3), params: { degree, interactionOnly } }))),
  ],
  edge: [
    { name: "one column", corpus: "reg_small", columns: ["x1"], params: { degree: 4, interactionOnly: false } },
    { name: "missing input → missing term", corpus: "edge_missing", columns: ["a", "b"], params: { degree: 2, interactionOnly: false } },
  ],
  fuzz: { seed: 36050, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { degree: 2 + Math.floor(r() * 2), interactionOnly: r() < 0.5 } }; } },
});
