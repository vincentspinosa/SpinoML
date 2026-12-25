/**
 * Lasso / ElasticNet selection=random and positive=True vs sklearn 1.10.0.
 *
 * Proven: positive soft-threshold + one-sided dual gap (cyclic) critical-point
 * parity. Random uses SpinoML xoshiro (sklearn rand_r seed identity deferred).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import { fitLasso, fitElasticNet } from "../../../../src/engine/enet-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnEnet(payload: Record<string, unknown>): {
  coef: number[];
  intercept: number;
} {
  const script = py("models/enet-random-positive/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

/** Deterministic fixture matching sklearn RandomState(0) layout. */
function fixture(): { X: number[]; y: number[]; rows: number[][] } {
  // Fixed small design with a negative true coef so positive=True bites.
  const rows = [
    [0.2, -0.1, 0.5, 0.3],
    [1.0, 0.4, -0.2, 0.1],
    [-0.3, 0.8, 0.6, -0.4],
    [0.5, -0.5, 1.1, 0.2],
    [1.2, 0.1, -0.7, 0.9],
    [-0.8, 0.3, 0.4, 1.0],
    [0.0, 1.0, -0.3, -0.2],
    [0.7, -0.2, 0.8, 0.5],
    [-0.4, 0.6, -0.5, 0.7],
    [0.9, -0.7, 0.2, -0.1],
    [0.3, 0.2, 0.9, 0.4],
    [-0.6, -0.3, 0.1, 0.8],
    [1.1, 0.5, -0.4, -0.6],
    [0.1, -0.9, 0.7, 0.3],
    [-0.2, 0.4, -0.8, 0.6],
    [0.6, 0.7, 0.0, -0.5],
    [-1.0, -0.1, 0.3, 0.2],
    [0.4, -0.6, -0.1, 1.2],
    [0.8, 0.0, 0.5, -0.3],
    [-0.5, 0.9, -0.6, 0.1],
  ];
  const w = [1.5, 0.0, -2.0, 0.8];
  const y = rows.map(
    (r, i) =>
      r[0]! * w[0]! +
      r[1]! * w[1]! +
      r[2]! * w[2]! +
      r[3]! * w[3]! +
      0.05 * ((i % 5) - 2),
  );
  return { X: rows.flat(), y, rows };
}

describe("Lasso/EN selection=random and positive=True", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("positive=True cyclic Lasso matches sklearn coef", () => {
    const { X, y, rows } = fixture();
    const fit = fitLasso(ex, X, y, 4, {
      alpha: 0.1,
      positive: true,
      selection: "cyclic",
      tol: 1e-8,
      maxIter: 5000,
    });
    const ref = sklearnEnet({
      X: rows,
      y,
      alpha: 0.1,
      positive: true,
      selection: "cyclic",
      tol: 1e-8,
      max_iter: 5000,
    });
    expect(fit.coef.every((c) => c >= -1e-15)).toBe(true);
    for (let j = 0; j < 4; j++) {
      expect(Math.abs(fit.coef[j]! - ref.coef[j]!)).toBeLessThan(1e-8);
    }
    expect(Math.abs(fit.intercept - ref.intercept)).toBeLessThan(1e-8);
  });

  it("positive=True cyclic ElasticNet matches sklearn", () => {
    const { X, y, rows } = fixture();
    const fit = fitElasticNet(ex, X, y, 4, {
      alpha: 0.2,
      l1Ratio: 0.7,
      positive: true,
      selection: "cyclic",
      tol: 1e-8,
      maxIter: 5000,
    });
    const ref = sklearnEnet({
      X: rows,
      y,
      alpha: 0.2,
      l1_ratio: 0.7,
      positive: true,
      selection: "cyclic",
      tol: 1e-8,
      max_iter: 5000,
    });
    for (let j = 0; j < 4; j++) {
      expect(Math.abs(fit.coef[j]! - ref.coef[j]!)).toBeLessThan(1e-8);
    }
    expect(Math.abs(fit.intercept - ref.intercept)).toBeLessThan(1e-8);
  });

  it("selection=random converges to non-negative coefs near cyclic positive", () => {
    const { X, y } = fixture();
    const cyclic = fitLasso(ex, X, y, 4, {
      alpha: 0.1,
      positive: true,
      selection: "cyclic",
      tol: 1e-8,
      maxIter: 5000,
    });
    const rnd = fitLasso(ex, X, y, 4, {
      alpha: 0.1,
      positive: true,
      selection: "random",
      seed: 0n,
      tol: 1e-8,
      maxIter: 8000,
    });
    expect(rnd.coef.every((c) => c >= -1e-15)).toBe(true);
    for (let j = 0; j < 4; j++) {
      expect(Math.abs(rnd.coef[j]! - cyclic.coef[j]!)).toBeLessThan(1e-5);
    }
  });

  it("cyclic without positive still allows negative coefs", () => {
    const { X, y, rows } = fixture();
    const fit = fitLasso(ex, X, y, 4, {
      alpha: 0.1,
      positive: false,
      selection: "cyclic",
      tol: 1e-8,
      maxIter: 5000,
    });
    const ref = sklearnEnet({
      X: rows,
      y,
      alpha: 0.1,
      positive: false,
      selection: "cyclic",
      tol: 1e-8,
      max_iter: 5000,
    });
    expect(fit.coef.some((c) => c < -1e-6)).toBe(true);
    for (let j = 0; j < 4; j++) {
      expect(Math.abs(fit.coef[j]! - ref.coef[j]!)).toBeLessThan(1e-8);
    }
  });
});
