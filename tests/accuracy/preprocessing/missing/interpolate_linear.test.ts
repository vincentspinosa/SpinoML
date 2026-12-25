/** interpolate_linear against pandas.Series.interpolate(method="linear" or "values", limit_area="inside") (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomNumbers } from "../ops.shared";
const spaced = (k: number) => ({ v: [1, null, null, 4 + k, null, 10, null, null, -k], t: [0, 0.5, 2, 3, 3.5 + k / 10, 7, 8, 8.25, 12] });

opSuite({
  op: "interpolate_linear",
  reference: "pandas.Series.interpolate(method=\"linear\" or \"values\", limit_area=\"inside\")",
  corpus: [
    ...["a", "b", "c"].map((c) => ({ name: `edge_missing ${c}`, corpus: "edge_missing", columns: [c], params: {} })),
    { name: "edge_missing a, b, c together", corpus: "edge_missing", columns: ["a", "b", "c"], params: {} },
    ...[0, 1, 2, 3, 4, 5].map((k) => ({ name: `spaced by an order column (${k})`, data: spaced(k), columns: ["v"], params: { orderBy: "t" } })),
    ...["nearest", "pad"].flatMap((method) => [
      { name: `edge_missing a, b, c, ${method}`, corpus: "edge_missing", columns: ["a", "b", "c"], params: { method } },
      ...[0, 2, 5].map((k) => ({ name: `${method}, spaced by an order column (${k})`, data: spaced(k), columns: ["v"], params: { method, orderBy: "t" } })),
    ]),
  ],
  edge: [
    { name: "a constant column with holes", data: { a: [2, null, 2, null, 2] }, columns: ["a"], params: { method: "linear", orderBy: null } },
    { name: "extreme magnitudes", data: { a: [1e300, null, -1e300, null, 1e-300] }, columns: ["a"], params: { method: "linear", orderBy: null } },
    { name: "ends stay missing", data: { v: [null, 1, null, 3, null] }, columns: ["v"], params: {} },
    { name: "nearest: equal distance takes the earlier value", data: { v: [1, null, null, null, 5, null, 7] }, columns: ["v"], params: { method: "nearest" } },
    { name: "pad: ends stay missing", data: { v: [null, 1, null, null, 4, null] }, columns: ["v"], params: { method: "pad" } },
    { name: "every value missing", corpus: "edge_missing", columns: ["all_missing"], params: {} },
  ],
  fuzz: { seed: 13426, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 30); let t = 0; const order = Array.from({ length: n }, () => (t += 0.1 + r() * 3));
      return { name: "", data: { v: randomNumbers(r, n, { missing: 0.4 }), t: order }, columns: ["v"], params: { method: ["linear", "nearest", "pad"][Math.floor(r() * 3)], ...(r() < 0.5 ? { orderBy: "t" } : {}) } }; } },
});
