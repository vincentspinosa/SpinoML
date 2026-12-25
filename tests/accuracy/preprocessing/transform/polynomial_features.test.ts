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
    { name: "degree 5 (the maximum), two columns", corpus: "reg_small", columns: ["x1", "x2"], params: { degree: 5, interactionOnly: false } },
    { name: "a constant column", corpus: "edge_constant", columns: ["const", "x"], params: { degree: 2, interactionOnly: false } },
    { name: "extreme magnitudes (products far from 1, without overflow)", data: { a: [1e150, -2e150, 3e-150], b: [1e-150, 5e-160, -2e100] }, columns: ["a", "b"], params: { degree: 2, interactionOnly: false } },
    { name: "one column", corpus: "reg_small", columns: ["x1"], params: { degree: 4, interactionOnly: false } },
    { name: "missing input → missing term", corpus: "edge_missing", columns: ["a", "b"], params: { degree: 2, interactionOnly: false } },
  ],
  fuzz: { seed: 36050, count: 150, make: (r) => { const n = 3 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n), b: randomNumbers(r, n, { integers: true }) }, columns: ["a", "b"], params: { degree: 2 + Math.floor(r() * 2), interactionOnly: r() < 0.5 } }; } },
});
