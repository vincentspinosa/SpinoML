/**
 * PCA Minka MLE (n_components='mle') vs sklearn 1.10.0.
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
  fitPca,
  transformPca,
  inverseTransformPca,
} from "../../../../src/engine/pca-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnMle(rows: number[][]): {
  n_components: number;
  noise_variance: number;
  explained_variance: number[];
} {
  const script = py("models/pca-minka-mle/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(rows),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("PCA Minka MLE", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("specialLogGamma matches math.lgamma on Minka half-integer args", () => {
    const script = py("models/pca-minka-mle/02.py", { v0: JSON.stringify(
      Array.from({ length: 32 }, (_, i) => (i + 2) / 2),
    ) });
    const r = pySpawn(script, { encoding: "utf8" });
    if (r.status !== 0) throw new Error(r.stderr || r.stdout);
    const ref: number[] = JSON.parse(r.stdout);
    for (let i = 0; i < ref.length; i++) {
      const z = (i + 2) / 2;
      const got = ex.specialLogGamma(z);
      expect(Math.abs(got - ref[i]!)).toBeLessThan(1e-12);
    }
  });

  it("low-rank + noise: mle selects same k as sklearn", () => {
    // Rank-3 signal in 8-D with isotropic-ish noise (well-conditioned for Jacobi SVD)
    const rows: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const t = (i + 1) * 0.17;
      const a = Math.sin(t);
      const b = Math.cos(1.3 * t);
      const c = Math.sin(0.4 * t + 0.9);
      const noise = (j: number) => 0.12 * Math.sin(2.1 * t + 0.37 * j);
      rows.push([
        1.0 * a + 0.1 * noise(0),
        0.8 * b + 0.1 * noise(1),
        0.6 * c + 0.1 * noise(2),
        0.5 * a + 0.4 * b + 0.1 * noise(3),
        0.3 * a + 0.5 * c + 0.1 * noise(4),
        0.4 * b + 0.3 * c + 0.1 * noise(5),
        0.2 * a + 0.2 * b + 0.2 * c + 0.1 * noise(6),
        0.1 * a - 0.2 * b + 0.3 * c + 0.1 * noise(7),
      ]);
    }
    const X = rows.flat();
    const fit = fitPca(ex, X, 8, { mode: "mle" });
    const ref = sklearnMle(rows);
    expect(fit.nComponents).toBe(ref.n_components);
    expect(fit.nComponents).toBeGreaterThanOrEqual(1);
    expect(Math.abs(fit.noiseVariance - ref.noise_variance)).toBeLessThan(
      1e-9,
    );
  });

  it("n_features=2: mle selects 1 (only admissible rank)", () => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      rows.push([i * 0.1 + Math.sin(i), 2 * i * 0.1 + Math.cos(i)]);
    }
    const fit = fitPca(ex, rows.flat(), 2, { mode: "mle" });
    const ref = sklearnMle(rows);
    expect(fit.nComponents).toBe(ref.n_components);
    expect(fit.nComponents).toBe(1);
  });

  it("mle refuses n_samples < n_features", () => {
    const X = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; // 2×5
    expect(() => fitPca(ex, X, 5, { mode: "mle" })).toThrow(
      /n_samples >= n_features/,
    );
  });

  it("n_features=1: mle selects k=0; transform empty (m×0)", () => {
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) rows.push([i * 0.1 + Math.sin(i)]);
    const fit = fitPca(ex, rows.flat(), 1, { mode: "mle" });
    const ref = sklearnMle(rows);
    expect(fit.nComponents).toBe(ref.n_components);
    expect(fit.nComponents).toBe(0);
    expect(fit.components.length).toBe(0);
    const scores = transformPca(ex, rows.flat(), fit);
    expect(scores.length).toBe(0);
    expect(() => inverseTransformPca(ex, scores, fit)).toThrow(/n_components=0/);
  });
});
