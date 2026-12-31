import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitKMeans, predictKMeans } from "../../../../src/engine/kmeans-api";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("K-Means clustering", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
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
});
