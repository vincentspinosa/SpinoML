/**
 * K-Means Lloyd with locked initial centers vs sklearn _kmeans_single_lloyd
 * (labels, inertia, centers). Elkan was removed (identical results to Lloyd).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import { fitKMeans } from "../../../../src/engine/kmeans-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sameClustering(a: number[], b: number[], k: number): boolean {
  const map = new Array(k).fill(-1);
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!;
    const y = b[i]!;
    if (map[x] === -1) map[x] = y;
    else if (map[x] !== y) return false;
  }
  return true;
}

function sklearnLloydWithCenters(
  X: number[][],
  centersInit: number[][],
  maxIter: number,
  tol: number,
): { labels: number[]; centers: number[]; inertia: number } {
  const script = py("models/kmeans-lloyd-locked/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify({
      X,
      centers: centersInit,
      max_iter: maxIter,
      tol,
    }),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("K-Means Lloyd (locked centers)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Lloyd with locked centers matches sklearn _kmeans_single_lloyd labels+inertia+centers", () => {
    const rows: number[][] = [];
    const Xflat: number[] = [];
    for (let i = 0; i < 15; i++) {
      rows.push([i * 0.02, 0]);
      Xflat.push(i * 0.02, 0);
      rows.push([3 + i * 0.02, 0]);
      Xflat.push(3 + i * 0.02, 0);
      rows.push([0, 3 + i * 0.02]);
      Xflat.push(0, 3 + i * 0.02);
    }
    const centersInit = [
      [0.1, 0.0],
      [3.1, 0.0],
      [0.0, 3.1],
    ];
    // tolScaled: sklearn single_lloyd receives already-scaled tol
    // (KMeans.fit multiplies by mean variance before calling). Compute same.
    let meanVar = 0;
    const nFeat = 2;
    const m = rows.length;
    for (let j = 0; j < nFeat; j++) {
      let s = 0;
      for (let i = 0; i < m; i++) s += rows[i]![j]!;
      const mu = s / m;
      let v = 0;
      for (let i = 0; i < m; i++) {
        const d = rows[i]![j]! - mu;
        v += d * d;
      }
      meanVar += v / m;
    }
    meanVar /= nFeat;
    const tolScaled = 1e-4 * meanVar;

    const ref = sklearnLloydWithCenters(rows, centersInit, 100, tolScaled);
    const fit = fitKMeans(ex, Xflat, 2, {
      nClusters: 3,
      maxIter: 100,
      tol: 1e-4,
      centersInit: centersInit.flat(),
      seed: 0n,
    });
    expect(sameClustering(fit.labels, ref.labels, 3)).toBe(true);
    expect(Math.abs(fit.inertia - ref.inertia)).toBeLessThan(1e-9);
    // Centers: match up to cluster permutation
    for (let c = 0; c < 3; c++) {
      const our = fit.centers.slice(c * 2, c * 2 + 2);
      let best = Infinity;
      for (let d = 0; d < 3; d++) {
        const refC = ref.centers.slice(d * 2, d * 2 + 2);
        const dist =
          (our[0]! - refC[0]!) ** 2 + (our[1]! - refC[1]!) ** 2;
        if (dist < best) best = dist;
      }
      expect(best).toBeLessThan(1e-18);
    }
  });

  it("rejects the removed elkan algorithm", () => {
    expect(() =>
      fitKMeans(ex, [0, 0, 1, 1, 5, 5], 2, {
        nClusters: 2,
        algorithm: "elkan" as never,
      }),
    ).toThrow(/Unknown K-Means algorithm/);
  });
});
