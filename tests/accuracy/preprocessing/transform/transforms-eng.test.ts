import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitYeoJohnsonLambda,
  transformYeoJohnson,
} from "../../../../src/engine/transforms-api";
import {
  lagFeature,
  rollingFeature,
  FACTORY_FEATURE_ENG,
} from "../../../../src/engine/feature-eng-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Yeo-Johnson", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("accepts non-positive values; fixed λ=1 ≈ identity shift form", () => {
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
});

describe("past values and rolling statistics, on rows in order", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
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
});
