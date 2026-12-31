/** The regression metrics against scikit-learn. */
import { metricSuite, normals, regressionCases, type MCase } from "./supervised.shared";

const reg = (name: string, yTrue: number[], yPred: number[]): MCase => ({ name, input: { task: "regression", yTrue, yPred } });

metricSuite({
  url: import.meta.url,
  task: "regression",
  seed: 31,
  fuzzCount: 200,
  corpus: () => ["reg_small", "reg_medium", "diabetes", "edge_constant", "edge_collinear", "edge_n_lt_p", "edge_categories"].flatMap((c, i) => regressionCases(c, 100 + 10 * i)),
  edge: () => [
    reg("extreme magnitudes (1e±150)", [1e150, -2e150, 3e-150, 4e150, 5e-150], [1.1e150, -2.2e150, 1e-150, 4.1e150, 6e-150]),
    reg("values near the smallest normal numbers (1e-300)", [1e-300, 2e-300, 0, 4e-300], [0, 2e-300, 1e-300, 4e-300]),
    reg("perfect predictions", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
    reg("constant target, imperfect predictions", [3, 3, 3, 3], [2.5, 3, 3.5, 3]),
    reg("constant target, perfect predictions", [3, 3, 3, 3], [3, 3, 3, 3]),
    reg("constant predictions", [1, 4, 2, 8, 5], [4, 4, 4, 4, 4]),
    reg("two rows", [1, 2], [1.5, 1.5]),
    reg("one row", [2], [3]),
    reg("a zero target (MAPE undefined)", [0, 1, 2, 3], [0.5, 1, 2, 3.5]),
    reg("negative values", [-1, 2, 3, 4], [1, 2, -3, 4]),
    reg("zeros in the target", [0, 1, 0, 3], [0.5, 1, 0.2, 2]),
    reg("ties in both", [1, 1, 2, 2, 3, 3], [2, 1, 2, 2, 3, 1]),
    reg("large offset (cancellation)", [1e9 + 1, 1e9 + 2, 1e9 + 4, 1e9 + 8], [1e9 + 1.5, 1e9 + 2.5, 1e9 + 3, 1e9 + 9]),
    reg("predictions far from every target", [1, 2, 3], [10, 20, 30]),
    reg("four rows", [1, 2, 4, 3], [1.1, 2.2, 3.7, 3.1]),
    reg("a low constant prediction", [1, 2, 3, 6], [2, 2, 2, 2]),
  ],
  fuzz: (r) => {
    const n = 2 + Math.floor(r() * 50);
    const pos = r() < 0.5;
    const ties = r() < 0.3;
    const y = normals(r, n).map((v) => (ties ? Math.round(v) : v)).map((v) => (pos ? Math.exp(v) : 3 * v));
    const yp = y.map((v) => (pos ? v * Math.exp(0.5 * normals(r, 1)[0]!) : v + normals(r, 1)[0]!));
    return { name: "", input: { task: "regression", yTrue: y, yPred: yp } };
  },
});
