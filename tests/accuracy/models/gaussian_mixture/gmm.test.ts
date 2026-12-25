import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitGmm, predictGmm } from "../../../../src/engine/gmm-api";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Gaussian Mixture", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers gaussian_mixture", () => {
    expect(listRegisteredAlgorithms()).toContain("gaussian_mixture");
  });

  it("full covariance separates two blobs", () => {
    const rows: number[] = [];
    for (let i = 0; i < 20; i++) {
      rows.push(i * 0.02, i * 0.01);
      rows.push(5 + i * 0.02, 5 + i * 0.01);
    }
    const fit = fitGmm(ex, rows, 2, {
      nComponents: 2,
      covarianceType: "full",
      initParams: "kmeans",
      seed: 0n,
      maxIter: 100,
    });
    expect(fit.weights).toHaveLength(2);
    expect(Math.abs(fit.weights[0]! + fit.weights[1]! - 1)).toBeLessThan(1e-9);
    expect(Number.isFinite(fit.lowerBound)).toBe(true);
    const { labels } = predictGmm(ex, rows, fit);
    const a = labels[0]!;
    const b = labels[1]!;
    expect(a).not.toBe(b);
    expect(labels.filter((_, i) => i % 2 === 0).every((l) => l === a)).toBe(
      true,
    );
    expect(labels.filter((_, i) => i % 2 === 1).every((l) => l === b)).toBe(
      true,
    );
  });

  it("diag and spherical recover two well-separated means", () => {
    const rows: number[] = [];
    for (let i = 0; i < 15; i++) {
      rows.push(0 + i * 0.01, 0);
      rows.push(4 + i * 0.01, 0);
    }
    for (const covarianceType of ["diag", "spherical"] as const) {
      const fit = fitGmm(ex, rows, 2, {
        nComponents: 2,
        covarianceType,
        seed: 0n,
      });
      const m0x = fit.means[0]!;
      const m1x = fit.means[2]!;
      expect(Math.abs(m0x - m1x)).toBeGreaterThan(2);
      expect(Number.isFinite(fit.lowerBound)).toBe(true);
    }
  });

  it("tied covariance runs and weights sum to 1", () => {
    const rows: number[] = [];
    for (let i = 0; i < 12; i++) {
      rows.push(i * 0.05, 0);
      rows.push(3 + i * 0.05, 1);
    }
    const fit = fitGmm(ex, rows, 2, {
      nComponents: 2,
      covarianceType: "tied",
      seed: 0n,
    });
    expect(fit.covariances).toHaveLength(4);
    expect(Math.abs(fit.weights.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(
      1e-9,
    );
  });
});
