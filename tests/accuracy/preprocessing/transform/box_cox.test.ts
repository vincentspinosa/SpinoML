/** box_cox against Box–Cox (80-digit decimal) with λ fixed, or by maximum likelihood (Brent, tol 1e-12; such cases at 1e-6: the likelihood is flat at its optimum); standardized as StandardScaler (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "box_cox",
  reference: "Box–Cox (80-digit decimal) with λ fixed, or by maximum likelihood (Brent, tol 1e-12; such cases at 1e-6: the likelihood is flat at its optimum); standardized as StandardScaler",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["iris", "wine", "breast_cancer"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 3);
      return [
        { name: `${corpus}, λ fixed 0.5`, corpus, columns: names, params: { lambda: 0.5, standardize: false } },
        { name: `${corpus}, λ fixed −1, standardized`, corpus, columns: names, params: { lambda: -1, standardize: true } },
        { name: `${corpus}, λ by maximum likelihood`, corpus, columns: names, params: { lambda: null, standardize: true }, tol: 1e-6 },
      ];
    }),
  ],
  edge: [
    { name: "missing values stay missing", data: { a: [1, 2, null, 4, 8, null, 3] }, columns: ["a"], params: { lambda: null, standardize: true }, tol: 1e-6 },
    { name: "a constant column → refused (scipy: data must not be constant)", data: { a: [3, 3, 3, 3] }, columns: ["a"], params: { lambda: null, standardize: true }, refuse: /constant/i },
    { name: "one training row, λ given", data: { a: [4] }, columns: ["a"], params: { lambda: 0.5, standardize: false } },
    { name: "extreme magnitudes, λ given", data: { a: [1e-300, 1e-150, 1, 1e150, 1e300] }, columns: ["a"], params: { lambda: 0.5, standardize: false } },
    { name: "λ = 0 (log)", data: { a: [0.5, 1, 2, 4, 10] }, columns: ["a"], params: { lambda: 0, standardize: false } },
    { name: "λ by likelihood, 70/30 split", corpus: "iris", columns: ["petal_length_cm"], params: { lambda: null, standardize: true }, split: true, tol: 1e-6 },
  ],
  fuzz: { seed: 24216, count: 60, make: (r) => { const n = 5 + Math.floor(r() * 30); return { name: "", data: { a: Array.from({ length: n }, () => 0.1 + r() * 20) }, columns: ["a"], params: { lambda: Math.round((r() - 0.5) * 60) / 10, standardize: r() < 0.5 } }; } },
});
