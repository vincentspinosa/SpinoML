import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitKMeans, predictKMeans } from "../../../../src/engine/kmeans-api";
import { fitAgglomerative } from "../../../../src/engine/agglomerative-api";
import "../../../../src/models/register-implemented";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("K-Means and agglomerative clustering", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers kmeans and agglomerative", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("kmeans");
    expect(ids).toContain("agglomerative");
  });

  it("K-Means separates two well-separated blobs", () => {
    const rows: number[] = [];
    for (let i = 0; i < 10; i++) {
      rows.push(0 + i * 0.01, 0);
      rows.push(10 + i * 0.01, 10);
    }
    const fit = fitKMeans(ex, rows, 2, {
      nClusters: 2,
      init: "k-means++",
      nInit: "auto",
      seed: 0n,
      maxIter: 100,
      tol: 1e-4,
    });
    expect(fit.labels).toHaveLength(20);
    const c0 = fit.labels.filter((l) => l === 0).length;
    const c1 = fit.labels.filter((l) => l === 1).length;
    expect(c0).toBe(10);
    expect(c1).toBe(10);
    expect(fit.inertia).toBeGreaterThanOrEqual(0);
    // Deterministic seed
    const fit2 = fitKMeans(ex, rows, 2, {
      nClusters: 2,
      init: "k-means++",
      seed: 0n,
    });
    expect(fit2.labels).toEqual(fit.labels);
    expect(fit2.inertia).toBe(fit.inertia);

    const pred = predictKMeans(ex, [0, 0, 10, 10], fit);
    expect(new Set(pred).size).toBe(2);
  });

  it("K-Means random init with n_init>1 is deterministic for seed", () => {
    const X = [0, 0, 1, 0, 0, 1, 1, 1, 5, 5, 6, 5, 5, 6, 6, 6];
    const a = fitKMeans(ex, X, 2, {
      nClusters: 2,
      init: "random",
      nInit: 5,
      seed: 0n,
    });
    const b = fitKMeans(ex, X, 2, {
      nClusters: 2,
      init: "random",
      nInit: 5,
      seed: 0n,
    });
    expect(a.labels).toEqual(b.labels);
    expect(a.inertia).toBe(b.inertia);
  });

  it("Ward agglomerative recovers two clusters on blobs", () => {
    // Interleaved construction: even indices near origin, odd near (10,10)
    const rows: number[] = [];
    for (let i = 0; i < 5; i++) {
      rows.push(i * 0.01, i * 0.01);
      rows.push(10 + i * 0.01, 10 + i * 0.01);
    }
    const fit = fitAgglomerative(ex, rows, 2, {
      nClusters: 2,
      linkage: "ward",
      returnTree: true,
    });
    expect(fit.nClusters).toBe(2);
    const even = [0, 2, 4, 6, 8].map((i) => fit.labels[i]!);
    const odd = [1, 3, 5, 7, 9].map((i) => fit.labels[i]!);
    expect(new Set(even).size).toBe(1);
    expect(new Set(odd).size).toBe(1);
    expect(even[0]).not.toBe(odd[0]);
    expect(fit.children.length).toBe((10 - 1) * 2);
  });

  it("single / complete / average linkages run and produce n_clusters", () => {
    const X = [0, 0, 1, 0, 0, 1, 10, 10, 11, 10, 10, 11];
    for (const linkage of ["single", "complete", "average"] as const) {
      const fit = fitAgglomerative(ex, X, 2, { nClusters: 2, linkage });
      expect(fit.nClusters).toBe(2);
    }
  });

  it("distance_threshold stops early", () => {
    const X = [0, 0, 0.1, 0, 10, 10];
    const fit = fitAgglomerative(ex, X, 2, {
      nClusters: null,
      linkage: "single",
      distanceThreshold: 0.5,
    });
    // Close pair merges; far point stays separate → 2 clusters
    expect(fit.nClusters).toBeGreaterThanOrEqual(2);
  });
});
