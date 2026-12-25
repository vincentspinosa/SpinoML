/**
 * KNN kd_tree / ball_tree vs sklearn 1.10.0 — neighbor & prediction identity
 * on unique-distance fixtures.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import {
  knnClassifyPredict,
  knnQueryNeighbors,
  knnRegressPredict,
} from "../../../../src/engine/knn-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnKnn(payload: Record<string, unknown>): {
  indices: number[][];
  distances: number[][];
  pred: number[];
} {
  const script = py("models/knn-trees/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

/** Small grid with unique pairwise distances from query points. */
function uniqueDistFixture(): {
  rows: number[][];
  X: number[];
  yReg: number[];
  yCls: number[];
  queries: number[][];
} {
  const rows = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.2],
    [1.1, 1.0],
    [2.0, 0.3],
    [0.4, 2.0],
    [1.7, 1.8],
    [2.5, 2.2],
  ];
  const yReg = [0, 1, 2, 3, 4, 5, 6, 7];
  const yCls = [0, 0, 1, 1, 0, 1, 0, 1];
  const queries = [
    [0.2, 0.1],
    [1.5, 0.5],
    [0.8, 1.5],
  ];
  return { rows, X: rows.flat(), yReg, yCls, queries };
}

describe("KNN kd_tree / ball_tree", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  for (const algorithm of ["kd_tree", "ball_tree"] as const) {
    it(`${algorithm}: neighbor indices match sklearn (unique distances)`, () => {
      const { rows, X, queries } = uniqueDistFixture();
      const k = 3;
      const ref = sklearnKnn({
        X: rows,
        Xq: queries,
        k,
        algorithm,
        leaf_size: 2,
      });
      for (let q = 0; q < queries.length; q++) {
        const got = knnQueryNeighbors(ex, X, 2, queries[q]!, {
          nNeighbors: k,
          algorithm,
          leafSize: 2,
          metric: "euclidean",
        });
        expect(got.indices).toEqual(ref.indices[q]);
        for (let i = 0; i < k; i++) {
          expect(
            Math.abs(got.distances[i]! - ref.distances[q]![i]!),
          ).toBeLessThan(1e-12);
        }
      }
    });

    it(`${algorithm}: regressor predictions match sklearn`, () => {
      const { rows, X, yReg, queries } = uniqueDistFixture();
      const Xq = queries.flat();
      const ref = sklearnKnn({
        X: rows,
        Xq: queries,
        y: yReg,
        k: 3,
        algorithm,
        leaf_size: 2,
        task: "regress",
        weights: "uniform",
      });
      const pred = knnRegressPredict(ex, X, yReg, 2, Xq, {
        nNeighbors: 3,
        algorithm,
        leafSize: 2,
        metric: "euclidean",
        weights: "uniform",
      });
      expect(pred).toEqual(ref.pred);
    });

    it(`${algorithm}: classifier predictions match sklearn`, () => {
      const { rows, X, yCls, queries } = uniqueDistFixture();
      const Xq = queries.flat();
      const ref = sklearnKnn({
        X: rows,
        Xq: queries,
        y: yCls,
        k: 3,
        algorithm,
        leaf_size: 2,
        task: "classify",
        weights: "uniform",
      });
      const r = knnClassifyPredict(ex, X, yCls, 2, 2, Xq, {
        nNeighbors: 3,
        algorithm,
        leafSize: 2,
        metric: "euclidean",
        weights: "uniform",
      });
      expect(r.pred).toEqual(ref.pred);
    });
  }

  it("tree neighbors match brute on unique distances", () => {
    const { X, queries } = uniqueDistFixture();
    for (const q of queries) {
      const brute = knnQueryNeighbors(ex, X, 2, q, {
        nNeighbors: 3,
        algorithm: "brute",
        metric: "euclidean",
      });
      for (const algorithm of ["kd_tree", "ball_tree"] as const) {
        const tree = knnQueryNeighbors(ex, X, 2, q, {
          nNeighbors: 3,
          algorithm,
          leafSize: 2,
          metric: "euclidean",
        });
        expect(tree.indices).toEqual(brute.indices);
      }
    }
  });

  it("auto resolves to kd_tree for small euclidean (sklearn)", () => {
    // n_features=2 ≤ 15, k << n/2 → kd_tree
    expect(ex.knnResolveAlgorithm(3, 40, 2, 5, 0, 2)).toBe(1);
  });
});
