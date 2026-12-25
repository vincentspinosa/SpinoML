/**
 * Rows exactly on a split threshold (Proving scientific accuracy §3.2): scikit-learn sends x ≤ threshold to the
 * left child. Added after the mutation run (§5.1): a `<` in the tree walk survived, no case had such a row.
 */
import { describe, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import "../../../../src/models/register-implemented";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import { py, pyRef } from "../../py-ref";
import { expectParity } from "../../record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
type C = { name: string; kind: "reg" | "clf"; X: number[][]; y: number[]; depth: number; Q: number[][] };
// Distinct training values on a grid of 1 (or 0.5): every midpoint threshold is exact in float32.
const grid = (n: number, f: (i: number) => number, step = 1): Array<[number, number]> => Array.from({ length: n }, (_, i) => [i * step, f(i)]);
const CASES: C[] = [
  { name: "step at 1.5", kind: "reg", X: [[0], [1], [2], [3]], y: [0, 0, 10, 10], depth: 1, Q: [[1.5], [1.4999], [1.5001]] },
  ...[3, 5, 8, 13, 21].map((n, k): C => { const g = grid(n, (i) => (i * 7 + k) % 5); return { name: `${n} rows, depth 3`, kind: "reg", X: g.map(([x]) => [x]), y: g.map(([, v]) => v), depth: 3, Q: g.slice(1).map(([x]) => [x - 0.5]) }; }),
  ...[6, 10].map((n): C => { const g = grid(n, (i) => (i % 3 === 0 ? 1 : 0), 0.5); return { name: `${n} rows, classes, grid 0.5`, kind: "clf", X: g.map(([x]) => [x]), y: g.map(([, v]) => v), depth: 4, Q: g.slice(1).map(([x]) => [x - 0.25]) }; }),
  { name: "step at 2.5, depth 1", kind: "reg", X: [[0], [1], [2], [3], [4], [5]], y: [1, 1, 1, 7, 7, 7], depth: 1, Q: [[2.5], [2.4], [2.6]] },
  { name: "negative values", kind: "reg", X: [[-4], [-3], [-2], [-1]], y: [3, 3, -1, -1], depth: 2, Q: [[-2.5], [-3.5], [-1.5]] },
  { name: "single row (edge)", kind: "reg", X: [[1]], y: [4], depth: 2, Q: [[1], [0]] },
];

describe("tree thresholds", () => {
  it("a row on a threshold goes left, as in scikit-learn", async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    const got = CASES.map((c) => {
      const spec = getAlgorithm(c.kind === "reg" ? "decision_tree_regressor" : "decision_tree_classifier");
      const fit = spec.fit(s.exports, { X: c.X.flat(), nFeatures: c.X[0]!.length, nRows: c.X.length, y: c.y, task: c.kind === "reg" ? "regression" : "binary", ...(c.kind === "clf" ? { nClasses: 2 } : {}) }, resolveAlgorithmParams(spec, { maxDepth: c.depth }));
      return spec.predict(s.exports, fit.state as never, c.Q.flat()).predictions;
    });
    const ref = pyRef<number[][]>(py("models/tree-thresholds/01.py"), { cases: CASES });
    CASES.forEach((c, i) => expectParity(import.meta.url, { area: "algorithm", id: c.kind === "reg" ? "decision_tree_regressor" : "decision_tree_classifier", kind: c.name.includes("edge") ? "edge" : "parity", case: `rows on thresholds: ${c.name}`, actual: got[i]!, expected: ref[i]!, tol: 0 }));
  });
});
