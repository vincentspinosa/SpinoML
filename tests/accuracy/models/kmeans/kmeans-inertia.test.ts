/**
 * k-means inertia against scikit-learn (Proving scientific accuracy §3.3). Added after the mutation run
 * (§5.1): the k-means suites compared the partition only, so a wrong inertia survived.
 */
import { describe, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import "../../../../src/models/register-implemented";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { py, pyRef } from "../../py-ref";
import { expectParity } from "../../record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function blobs(seed: number, k: number, per: number): number[][] {
  const r = seeded(seed);
  const g = () => r() + r() + r() + r() - 2;
  return Array.from({ length: k * per }, (_, i) => { const c = Math.floor(i / per); return [12 * Math.cos((2 * Math.PI * c) / k) + g(), 12 * Math.sin((2 * Math.PI * c) / k) + g()]; });
}
const CASES: Array<[string, number[][], number]> = [
  ...[2, 3, 4, 5, 6].map((k): [string, number[][], number] => [`${k} blobs`, blobs(300 + k, k, 30), k]),
  ["clusters corpus, k 4", loadCorpus("clusters").matrix().map((r) => r.slice(0, 3)), 4],
  ["3 blobs, 200 rows each", blobs(7, 3, 200), 3],
  ["2 blobs, 5 rows each", blobs(8, 2, 5), 2],
  ["6 blobs, 12 rows each", blobs(9, 6, 12), 6],
  ["4 blobs, 50 rows each", blobs(10, 4, 50), 4],
  ["one cluster (edge)", blobs(11, 1, 25), 1],
];

describe("kmeans inertia", () => {
  it("inertia = scikit-learn's inertia_ and = Σ‖x − centre‖² of SpinoML's own labels", async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    const spec = getAlgorithm("kmeans");
    const fits = CASES.map(([, X, k]) => spec.fit(s.exports, { X: X.flat(), nFeatures: X[0]!.length, nRows: X.length, task: "clustering" }, resolveAlgorithmParams(spec, { nClusters: k, nInit: 10, tol: 1e-12, maxIter: 1000, seed: "1" })).state as unknown as { inertia: number; centers: number[]; labels: number[] });
    const ref = pyRef<number[][]>(py("models/kmeans-inertia/01.py"), { cases: CASES.map(([, X, k], i) => ({ X, k, centers: fits[i]!.centers, labels: fits[i]!.labels })) });
    CASES.forEach(([name], i) => {
      expectParity(import.meta.url, { area: "algorithm", id: "kmeans", kind: name.includes("edge") ? "edge" : "parity", case: `inertia: ${name}`, actual: [fits[i]!.inertia, fits[i]!.inertia], expected: ref[i]!, tol: 1e-10 });
    });
  });
});
