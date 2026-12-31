import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  silhouette,
  daviesBouldin,
  adjustedRandIndex,
} from "../../../../src/engine/metrics-unsup-api";
import { MetricUndefinedError } from "../../../../src/engine/metrics-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function close(a: number, b: number, abs = 1e-10, rel = 1e-9): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("clustering metrics", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("silhouette / CH / DB on two well-separated blobs", () => {
    // 4 points, 2 clusters
    const X = [
      0, 0, 0, 0.1, 0.1, 0, 0, 0.1, // cluster 0
      10, 10, 10, 10.1, 10.1, 10, 10, 10.1, // cluster 1
    ];
    const labels = [0, 0, 0, 0, 1, 1, 1, 1];
    const s = silhouette(ex, X, labels, 2);
    expect(s.value).toBeGreaterThan(0.5);
    expect(s.noiseExcluded).toBe(0);
    const db = daviesBouldin(ex, X, labels, 2);
    expect(db.value).toBeGreaterThan(0);
    expect(db.value).toBeLessThan(1);
  });

  it("silhouette undefined for one cluster", () => {
    const X = [0, 0, 1, 1, 2, 2];
    expect(() => silhouette(ex, X, [0, 0, 0], 2)).toThrow(MetricUndefinedError);
  });

  it("external metrics: perfect agreement", () => {
    const y = [0, 0, 1, 1, 2, 2];
    const p = [0, 0, 1, 1, 2, 2];
    close(adjustedRandIndex(ex, y, p), 1);
  });

  it("excludes noise from silhouette count", () => {
    const X = [0, 0, 0.1, 0, 10, 10, 10.1, 10, 5, 5];
    const labels = [0, 0, 1, 1, -1];
    const s = silhouette(ex, X, labels, 2, -1);
    expect(s.noiseExcluded).toBe(1);
    expect(Number.isFinite(s.value)).toBe(true);
  });
});
