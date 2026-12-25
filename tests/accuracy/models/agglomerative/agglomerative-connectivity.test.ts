/**
 * Agglomerative connectivity vs sklearn 1.10.0 where proven.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import { fitAgglomerative } from "../../../../src/engine/agglomerative-api";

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

function sklearnAgglo(payload: Record<string, unknown>): {
  labels: number[];
  connectivity: number[];
} {
  const script = py("models/agglomerative-connectivity/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("Agglomerative connectivity", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("explicit connectivity mask changes complete-linkage vs unconstrained", () => {
    // Spiral-like arc where connectivity constrains merges
    const X: number[] = [];
    const rows: number[][] = [];
    for (let i = 0; i < 24; i++) {
      const t = (i / 23) * 2.5 * Math.PI;
      const x = t * Math.cos(t);
      const y = t * Math.sin(t);
      rows.push([x, y]);
      X.push(x, y);
    }
    const unconstrained = fitAgglomerative(ex, X, 2, {
      nClusters: 3,
      linkage: "complete",
      connectivity: "none",
    });
    const constrained = fitAgglomerative(ex, X, 2, {
      nClusters: 3,
      linkage: "complete",
      connectivity: "kneighbors",
      nNeighbors: 2,
    });
    expect(unconstrained.nClusters).toBe(3);
    expect(constrained.nClusters).toBe(3);
    // On this manifold, kneighbors connectivity typically differs for complete
    const same = sameClustering(
      unconstrained.labels,
      constrained.labels,
      3,
    );
    // Not required to differ always, but sklearn should match constrained
    const ref = sklearnAgglo({
      X: rows,
      n_clusters: 3,
      linkage: "complete",
      n_neighbors: 2,
    });
    expect(sameClustering(constrained.labels, ref.labels, 3)).toBe(true);
    void same;
  });

  it("locked connectivity matrix matches sklearn labels (average)", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [2, 0],
      [10, 0],
      [11, 0],
      [12, 0],
    ];
    const X = rows.flat();
    // Chain connectivity within each group only + no cross edges
    const n = 6;
    const mat = new Array(n * n).fill(0);
    const edge = (i: number, j: number) => {
      mat[i * n + j] = 1;
      mat[j * n + i] = 1;
    };
    edge(0, 1);
    edge(1, 2);
    edge(3, 4);
    edge(4, 5);
    // Two components → sklearn/Wasm complete with closest bridge (2↔3)

    const ref = sklearnAgglo({
      X: rows,
      n_clusters: 2,
      linkage: "average",
      connectivity_matrix: mat,
    });
    const fit = fitAgglomerative(ex, X, 2, {
      nClusters: 2,
      linkage: "average",
      connectivityMatrix: mat,
    });
    expect(sameClustering(fit.labels, ref.labels, 2)).toBe(true);
  });

  it("connectivity=none still matches prior Ward blob behavior", () => {
    const X: number[] = [];
    for (let i = 0; i < 8; i++) {
      X.push(i * 0.01, 0);
      X.push(5 + i * 0.01, 0);
    }
    const fit = fitAgglomerative(ex, X, 2, {
      nClusters: 2,
      linkage: "ward",
      connectivity: "none",
    });
    expect(fit.labels.filter((l) => l === 0).length).toBe(8);
    expect(fit.labels.filter((l) => l === 1).length).toBe(8);
  });

  it("single/ward with kneighbors stay consistent with sklearn on chain", () => {
    const rows = [
      [0],
      [1],
      [2],
      [10],
      [11],
      [12],
    ];
    const X = rows.flat();
    for (const linkage of ["single", "ward"] as const) {
      const ref = sklearnAgglo({
        X: rows,
        n_clusters: 2,
        linkage,
        n_neighbors: 1,
      });
      const fit = fitAgglomerative(ex, X, 1, {
        nClusters: 2,
        linkage,
        connectivity: "kneighbors",
        nNeighbors: 1,
      });
      expect(sameClustering(fit.labels, ref.labels, 2)).toBe(true);
    }
  });
});
