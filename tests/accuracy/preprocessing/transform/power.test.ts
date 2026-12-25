/** power against numpy.power (undefined results → missing) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, corpusData, randomNumbers } from "../ops.shared";

opSuite({
  op: "power",
  reference: "numpy.power (undefined results → missing)",
  corpus: [
    ...["reg_small", "diabetes", "edge_nonpositive"].flatMap((corpus) => {
      const d = corpusData(corpus); const num = Object.keys(d).filter((k) => d[k]!.every((v) => v === null || typeof v === "number"));
      return [0.5, 2, -1, 1 / 3].map((exponent) => ({ name: `${corpus} ^ ${exponent.toPrecision(3)}`, corpus, columns: num.slice(0, 3), params: { exponent, shift: 0 } }));
    }),
  ],
  edge: [
    { name: "exponent 0: every value 1 (0 ^ 0 = 1, as numpy)", corpus: "edge_nonpositive", columns: ["with_zero", "positive"], params: { exponent: 0, shift: 0 } },
    { name: "a constant column", corpus: "edge_constant", columns: ["const", "near_const"], params: { exponent: 2, shift: 0 } },
    { name: "shift then root", corpus: "edge_nonpositive", columns: ["with_negative"], params: { exponent: 0.5, shift: 3 } },
    { name: "overflow → missing", corpus: "edge_magnitudes", columns: ["huge", "tiny"], params: { exponent: 2 } },
    { name: "zero to a negative power → missing", data: { a: [0, 1, -2, null] }, columns: ["a"], params: { exponent: -2 } },
  ],
  fuzz: { seed: 48320, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 30); return { name: "", data: { a: randomNumbers(r, n, { scale: 10 ** (r() * 8 - 4) }) }, columns: ["a"], params: { exponent: [0.5, 2, 3, -1, 1.7, -0.5, 1 / 3][Math.floor(r() * 7)], shift: r() < 0.3 ? Math.round((r() - 0.5) * 10) : 0 } }; } },
});
