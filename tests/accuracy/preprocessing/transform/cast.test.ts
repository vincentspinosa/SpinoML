/** cast against Python float / int, and JavaScript Number-to-String (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "cast",
  reference: "Python float / int, and JavaScript Number-to-String",
  corpus: [
    ...["reg_small", "iris", "diabetes", "clusters"].flatMap((corpus) => {
      const names = Object.keys(corpusData(corpus));
      return [
        { name: `${corpus} → Integer (failures → missing)`, corpus, columns: names.slice(0, 2), params: { to: "Integer", failuresToMissing: true } },
        { name: `${corpus} → Text`, corpus, columns: names.slice(0, 2), params: { to: "Text" } },
      ];
    }),
    { name: "edge_categories cat → Text", corpus: "edge_categories", columns: ["cat"], params: { to: "Text" } },
    { name: "edge_dates n → Categorical", corpus: "edge_dates", columns: ["n"], params: { to: "Categorical" } },
  ],
  edge: [
    { name: "extreme magnitudes → Text (exponent notation)", corpus: "edge_magnitudes", columns: ["huge", "tiny", "subnormal", "mixed"], params: { to: "Text" } },
    { name: "zeros and negatives → Integer", corpus: "edge_nonpositive", columns: ["with_zero", "with_negative", "positive"], params: { to: "Integer", failuresToMissing: true } },
    { name: "numeric text → Float", data: { t: ["1.5", "-2", "3e2", "abc", " 4 ", null, ".5", "1e-7"] }, columns: ["t"], params: { to: "Float", failuresToMissing: true } },
  ],
  fuzz: { seed: 96118, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 25); const data = { a: randomNumbers(r, n, { integers: r() < 0.5, scale: 10 ** (r() * 30 - 15) }) };
      return { name: "", data, columns: ["a"], params: { to: ["Integer", "Text", "Float", "Categorical"][Math.floor(r() * 4)], failuresToMissing: true } }; } },
});
