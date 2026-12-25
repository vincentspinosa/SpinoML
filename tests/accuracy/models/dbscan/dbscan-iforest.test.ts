import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitDbscan } from "../../../../src/engine/dbscan-api";
import {
  fitIsolationForest,
  scoreIsolationForest,
} from "../../../../src/engine/iforest-api";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("DBSCAN and Isolation Forest", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers dbscan and isolation_forest", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("dbscan");
    expect(ids).toContain("isolation_forest");
  });

  it("DBSCAN finds two dense blobs and marks gap as noise", () => {
    const rows: number[] = [];
    // Blob A around (0,0)
    for (let i = 0; i < 8; i++) rows.push(i * 0.05, i * 0.02);
    // Noise
    rows.push(5, 5);
    // Blob B around (10,10)
    for (let i = 0; i < 8; i++) rows.push(10 + i * 0.05, 10 + i * 0.02);

    const fit = fitDbscan(ex, rows, 2, {
      eps: 0.5,
      minSamples: 3,
      metric: "euclidean",
    });
    expect(fit.labels[8]).toBe(-1); // gap point
    const a = fit.labels[0]!;
    const b = fit.labels[9]!;
    expect(a).not.toBe(-1);
    expect(b).not.toBe(-1);
    expect(a).not.toBe(b);
    expect(fit.labels.slice(0, 8).every((l) => l === a)).toBe(true);
    expect(fit.labels.slice(9).every((l) => l === b)).toBe(true);
    expect(fit.nCoreSamples).toBeGreaterThan(0);
  });

  it("Isolation Forest: c(n) matches sklearn formula; outliers score lower", () => {
    expect(ex.averagePathLength(1)).toBe(0);
    expect(ex.averagePathLength(2)).toBe(1);
    const c10 = ex.averagePathLength(10);
    const expected =
      2 * (Math.log(9) + 0.5772156649015328606) - (2 * 9) / 10;
    expect(Math.abs(c10 - expected)).toBeLessThan(1e-12);

    // Dense inliers + far outliers
    const rows: number[] = [];
    for (let i = 0; i < 40; i++) {
      rows.push(i * 0.01, i * 0.01);
    }
    rows.push(50, 50);
    rows.push(-40, 30);

    const fit = fitIsolationForest(ex, rows, 2, {
      nEstimators: 50,
      maxSamples: "auto",
      contamination: "auto",
      seed: 0n,
    });
    expect(fit.offset).toBe(-0.5);
    expect(fit.maxSamples).toBe(Math.min(256, 42));
    expect(fit.predictions).toHaveLength(42);

    const inlierScore =
      fit.scores.slice(0, 40).reduce((a, b) => a + b, 0) / 40;
    const outlierScore = (fit.scores[40]! + fit.scores[41]!) / 2;
    // sklearn score_samples: higher = more normal
    expect(inlierScore).toBeGreaterThan(outlierScore);

    const scored = scoreIsolationForest(ex, [50, 50, 0, 0], fit);
    expect(scored.predictions).toHaveLength(2);
    expect(scored.scores[1]!).toBeGreaterThan(scored.scores[0]!);
  });
});
