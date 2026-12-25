import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitBoxCoxLambda,
  transformBoxCox,
  fitTransformBoxCox,
  fitYeoJohnsonLambda,
  transformYeoJohnson,
  fitTransformQuantile,
  fitTransformBin,
  FACTORY_TRANSFORM,
} from "../../../../src/engine/transforms-api";
import {
  polynomialPowers,
  pairwiseInteractions,
  lagFeature,
  rollingFeature,
  cumulativeFeature,
  FACTORY_FEATURE_ENG,
} from "../../../../src/engine/feature-eng-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("P-28 Box-Cox / Yeo-Johnson / quantile / binning", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Box-Cox λ≈0 on log-spaced positives; λ=0 is log; rejects non-positive", () => {
    const values = Array.from({ length: 40 }, (_, i) => Math.exp((i + 1) / 20));
    const valid = values.map(() => true);
    const lam = fitBoxCoxLambda(ex, values, valid);
    expect(Math.abs(lam)).toBeLessThan(0.05);

    const logged = transformBoxCox(ex, values, valid, 0);
    expect(logged.values[0]).toBeCloseTo(Math.log(values[0]!), 12);

    expect(() => transformBoxCox(ex, [0, 1], [true, true], 0.5)).toThrow();
  });

  it("Box-Cox fits on train rows only (held-out not in MLE)", () => {
    const values = [1, 2, 3, 4, 5, 1000];
    const valid = values.map(() => true);
    const full = fitBoxCoxLambda(ex, values, valid);
    const trainOnly = fitTransformBoxCox(ex, values, valid, {
      fitRowIndices: [0, 1, 2, 3, 4],
    });
    expect(trainOnly.lambda).not.toBeCloseTo(full, 2);
    expect(trainOnly.values.length).toBe(6);
  });

  it("Yeo-Johnson accepts non-positive; fixed λ=1 ≈ identity shift form", () => {
    const values = [-2, -1, 0, 1, 2];
    const valid = values.map(() => true);
    const lam = fitYeoJohnsonLambda(ex, values, valid);
    expect(Number.isFinite(lam)).toBe(true);

    // λ=1, x≥0: ((x+1)-1)/1 = x; x<0: -((-x+1)-1)/1 = x
    const id = transformYeoJohnson(ex, values, valid, 1);
    for (let i = 0; i < values.length; i++) {
      expect(id.values[i]).toBeCloseTo(values[i]!, 12);
    }
  });

  it("quantile transform uniform/normal; factory 1000; train-only fit", () => {
    const values = Array.from({ length: 20 }, (_, i) => i + 1);
    const valid = values.map(() => true);
    const uni = fitTransformQuantile(ex, values, valid, {
      nQuantiles: 10,
      output: "uniform",
    });
    expect(uni.quantiles.length).toBe(10);
    expect(uni.values[0]).toBeCloseTo(0, 5);
    expect(uni.values[19]).toBeCloseTo(1, 5);

    const nor = fitTransformQuantile(ex, values, valid, {
      nQuantiles: 10,
      output: "normal",
    });
    // Ends map near ±∞ tails; midpoint of sorted sample is near 0
    expect(nor.values[0]!).toBeLessThan(nor.values[10]!);
    expect(Math.abs(nor.values[9]!)).toBeLessThan(0.5);
    expect(ex.specialInvNorm(0.975)).toBeCloseTo(1.95996398454, 10);

    // Train without extremes — held-out extremes clamp
    const withSpike = [...values, 1000];
    const spikeValid = withSpike.map(() => true);
    const fit = fitTransformQuantile(ex, withSpike, spikeValid, {
      fitRowIndices: Array.from({ length: 20 }, (_, i) => i),
      nQuantiles: 10,
      output: "uniform",
    });
    expect(fit.values[20]).toBe(1);
  });

  it("binning quantile/uniform factory 5; explicit edges", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const valid = values.map(() => true);
    const q = fitTransformBin(ex, values, valid, {
      nBins: FACTORY_TRANSFORM.nBins,
      strategy: "quantile",
    });
    expect(q.edges.length).toBe(6);
    expect(q.values[0]).toBe(0);
    expect(q.values[9]).toBe(4);

    const u = fitTransformBin(ex, values, valid, {
      nBins: 5,
      strategy: "uniform",
    });
    expect(u.edges[0]).toBe(1);
    expect(u.edges[5]).toBe(10);

    const exb = fitTransformBin(ex, values, valid, {
      strategy: "explicit",
      edges: [0, 3, 6, 11],
    });
    expect(exb.values[0]).toBe(0); // 1 ∈ [0,3)
    expect(exb.values[4]).toBe(1); // 5 ∈ [3,6)
    expect(exb.values[5]).toBe(2); // 6 on interior right edge → last bin (closed)
  });
});

describe("P-20 / P-17 feature engineering (order-confirmed)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("polynomial powers degree 2–5; factory 2 → x²", () => {
    const values = [2, 3, -2];
    const valid = [true, true, true];
    const { columns } = polynomialPowers(
      ex,
      values,
      valid,
      FACTORY_FEATURE_ENG.polyDegree,
    );
    expect(columns.length).toBe(1);
    expect(columns[0]).toEqual([4, 9, 4]);
    const d3 = polynomialPowers(ex, [2], [true], 3);
    expect(d3.columns[0]![0]).toBe(4);
    expect(d3.columns[1]![0]).toBe(8);
  });

  it("pairwise interactions", () => {
    // rows: [1,2], [3,4]
    const X = [1, 2, 3, 4];
    const valid = X.map(() => true);
    const { columns, pairs } = pairwiseInteractions(ex, X, valid, 2, 2, [0, 1]);
    expect(pairs).toEqual([[0, 1]]);
    expect(columns[0]).toEqual([2, 12]);
  });

  it("lag factory 1 on ordered sequence", () => {
    const values = [10, 20, 30, 40];
    const valid = values.map(() => true);
    const out = lagFeature(ex, values, valid, FACTORY_FEATURE_ENG.lag);
    expect(out.valid).toEqual([false, true, true, true]);
    expect(out.values.slice(1)).toEqual([10, 20, 30]);
  });

  it("rolling trailing mean factory window 3, minPeriods=window", () => {
    const values = [10, 20, 30, 40];
    const valid = values.map(() => true);
    const out = rollingFeature(ex, values, valid, {
      window: FACTORY_FEATURE_ENG.rollWindow,
      kind: "mean",
    });
    expect(out.valid).toEqual([false, false, true, true]);
    expect(out.values[2]).toBe(20);
    expect(out.values[3]).toBe(30);
  });

  it("rolling missing: default missing window → missing; skipMissing computes", () => {
    const values = [1, 0, 3, 4];
    const valid = [true, false, true, true];
    const strict = rollingFeature(ex, values, valid, {
      window: 2,
      kind: "sum",
    });
    expect(strict.valid[2]).toBe(false); // window includes missing
    const skip = rollingFeature(ex, values, valid, {
      window: 2,
      minPeriods: 1,
      skipMissing: true,
      kind: "sum",
    });
    expect(skip.valid[2]).toBe(true);
    expect(skip.values[2]).toBe(3);
  });

  it("cumulative sum; skipMissing=0 propagates missing forever after gap", () => {
    const values = [1, 2, 0, 4];
    const valid = [true, true, false, true];
    const prop = cumulativeFeature(ex, values, valid, {
      kind: "sum",
      skipMissing: false,
    });
    expect(prop.values.slice(0, 2)).toEqual([1, 3]);
    expect(prop.valid[2]).toBe(false);
    expect(prop.valid[3]).toBe(false);

    const skip = cumulativeFeature(ex, values, valid, {
      kind: "sum",
      skipMissing: true,
    });
    expect(skip.valid[3]).toBe(true);
    expect(skip.values[3]).toBe(7); // 1+2+4
  });
});
