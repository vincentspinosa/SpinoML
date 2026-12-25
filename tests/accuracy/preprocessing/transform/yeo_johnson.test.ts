/** yeo_johnson against Yeo–Johnson (80-digit decimal) with λ fixed, or by maximum likelihood (Brent, tol 1e-12; such cases at 1e-6); standardized as StandardScaler (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "yeo_johnson",
  reference: "Yeo–Johnson (80-digit decimal) with λ fixed, or by maximum likelihood (Brent, tol 1e-12; such cases at 1e-6); standardized as StandardScaler",
  script: "preprocessing/ops2.py",
  corpus: [
    ...["reg_small", "diabetes", "wine", "iris", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus)).slice(0, 3);
      return [
        { name: `${corpus}, λ fixed 0.5`, corpus, columns: names, params: { lambda: 0.5, standardize: false } },
        { name: `${corpus}, λ fixed −1, standardized`, corpus, columns: names, params: { lambda: -1, standardize: true } },
        { name: `${corpus}, λ by maximum likelihood`, corpus, columns: names, params: { lambda: null, standardize: true }, tol: 1e-6 },
      ];
    }),
  ],
  edge: [
    { name: "a constant column", data: { a: [3, 3, 3, 3] }, columns: ["a"], params: { lambda: 0.7, standardize: false } },
    { name: "one training row, λ given", data: { a: [-4] }, columns: ["a"], params: { lambda: 0.7, standardize: false } },
    { name: "extreme magnitudes, λ given", corpus: "edge_magnitudes", columns: ["tiny", "mixed"], params: { lambda: 0.5, standardize: false } },
    { name: "λ = 0 and 2 (log branches)", data: { a: [-3, -1, 0, 1, 3] }, columns: ["a"], params: { lambda: 0, standardize: false } },
    { name: "λ = 2", data: { a: [-3, -1, 0, 1, 3] }, columns: ["a"], params: { lambda: 2, standardize: false } },
    { name: "missing values", corpus: "edge_missing", columns: ["a"], params: { lambda: 0.7, standardize: true } },
  ],
  fuzz: { seed: 46855, count: 80, make: (r) => { const n = 5 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { missing: 0 }) }, columns: ["a"], params: { lambda: Math.round((r() - 0.5) * 60) / 10, standardize: r() < 0.5 } }; } },
});
