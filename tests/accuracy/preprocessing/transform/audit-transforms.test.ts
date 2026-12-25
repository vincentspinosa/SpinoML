/**
 * Audit 1 corrections (TRANS-03/04/06) vs scipy / scikit-learn:
 * - Box-Cox / Yeo-Johnson λ is not clamped to [−2, 2];
 * - QuantileTransformer(normal) never returns ±∞ and handles ties like sklearn;
 * - KBinsDiscretizer drops duplicate quantile edges and assigns bins like sklearn.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitBoxCoxLambda,
  fitYeoJohnsonLambda,
  fitTransformQuantile,
  fitTransformBin,
} from "../../../../src/engine/transforms-api";
import { maxAbsDiff, pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("Distribution transforms vs scipy/sklearn", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  // Left-skewed positive data: x = u^(1/4) → MLE λ ≈ 4 (outside the old [−2, 2] clamp).
  const leftSkew = Array.from({ length: 200 }, (_, i) => Math.pow(1 + i * 5, 0.25));
  // Strongly right-skewed data: x = u^(−1/4) − 1 → Yeo-Johnson λ ≈ −4 (below the old clamp).
  const yjData = Array.from({ length: 200 }, (_, i) => Math.pow((i + 1) / 201, -0.25) - 1);

  it("Box-Cox λ = scipy.stats.boxcox λ, including λ > 2", () => {
    const ref = pyRef<{ lam: number }>(
      py("preprocessing/audit-transforms/01.py"),
      { x: leftSkew },
    );
    expect(ref.lam).toBeGreaterThan(2);
    const lam = fitBoxCoxLambda(ex, leftSkew, leftSkew.map(() => true));
    // scipy's Brent stops at ~1.5e-8 relative tolerance on λ.
    expect(Math.abs(lam - ref.lam)).toBeLessThan(1e-5);
  });

  it("Yeo-Johnson λ = sklearn PowerTransformer λ, including λ < −2", () => {
    const ref = pyRef<{ lam: number }>(
      py("preprocessing/audit-transforms/02.py"),
      { x: yjData },
    );
    expect(ref.lam).toBeLessThan(-2);
    const lam = fitYeoJohnsonLambda(ex, yjData, yjData.map(() => true));
    expect(Math.abs(lam - ref.lam)).toBeLessThan(1e-5);
  });

  it("quantile transform (normal and uniform) = sklearn, finite at the extremes, ties mid-rank", () => {
    // Discrete data with many ties + values beyond the fitted range at transform.
    const train = [1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 5, 5, 6, 7, 7, 7, 8, 9, 10, 10];
    const query = [0, 1, 2, 3, 5, 7, 10, 12];
    const ref = pyRef<{ normal: number[]; uniform: number[] }>(
      py("preprocessing/audit-transforms/03.py"),
      { train, query },
    );
    const all = [...train, ...query];
    const valid = all.map(() => true);
    const fitRows = train.map((_, i) => i);
    for (const output of ["normal", "uniform"] as const) {
      const r = fitTransformQuantile(ex, all, valid, {
        fitRowIndices: fitRows,
        nQuantiles: 20,
        output,
      });
      const got = r.values.slice(train.length);
      expect(got.every((v) => Number.isFinite(v))).toBe(true);
      expect(maxAbsDiff(got, ref[output])).toBeLessThan(1e-9);
    }
  });

  it("quantile bins on tied data = sklearn KBinsDiscretizer (duplicate edges removed)", () => {
    const x = [0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 5, 5, 6, 7, 8, 9, 9, 9];
    const ref = pyRef<{ edges: number[]; bins: number[] }>(
      py("preprocessing/audit-transforms/04.py"),
      { x },
    );
    const r = fitTransformBin(ex, x, x.map(() => true), { nBins: 8, strategy: "quantile" });
    expect(maxAbsDiff(r.edges, ref.edges)).toBeLessThan(1e-12);
    expect(r.values).toEqual(ref.bins);
    expect(r.nBinsEffective).toBe(ref.edges.length - 1);
    expect(r.binsReduced).toBe(true);
  });

  it("constant column → one bin [−∞, ∞] (sklearn)", () => {
    const r = fitTransformBin(ex, [4, 4, 4], [true, true, true], { nBins: 5 });
    expect(r.edges).toEqual([-Infinity, Infinity]);
    expect(r.values).toEqual([0, 0, 0]);
  });
});
