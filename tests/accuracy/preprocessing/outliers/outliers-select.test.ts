import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  FACTORY_OUTLIER,
  fitOutlierZ,
  fitOutlierModZ,
  fitOutlierIqr,
  fitOutlierPercentile,
  detectOutliers,
  applyOutlierAction,
} from "../../../../src/engine/outliers-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("outliers", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Z-score: factory 3, sample std; far point flagged; missing never flagged", () => {
    // N=12 zeros + one spike: z_spike = 11/√12 ≈ 3.18 > 3
    const values = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 100];
    const valid = values.map(() => true);
    const state = fitOutlierZ(ex, values, valid);
    expect(state.threshold).toBe(FACTORY_OUTLIER.zThreshold);
    expect(state.mean).toBeCloseTo(100 / 13, 10);
    const flags = detectOutliers(ex, values, valid, state);
    expect(flags[12]).toBe(true);
    expect(flags.slice(0, 12).every((f) => !f)).toBe(true);

    const withMiss = [...values];
    const missValid = [...valid];
    missValid[12] = false;
    const flagsMiss = detectOutliers(ex, withMiss, missValid, state);
    expect(flagsMiss[12]).toBe(false);
  });

  it("modified Z uses median/MAD × 1.4826; factory threshold 3.5", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100];
    const valid = values.map(() => true);
    const state = fitOutlierModZ(ex, values, valid);
    expect(state.threshold).toBe(FACTORY_OUTLIER.modZThreshold);
    expect(state.median).toBe(5.5);
    const flags = detectOutliers(ex, values, valid, state);
    expect(flags[9]).toBe(true);
  });

  it("IQR factory 1.5 and percentile 1–99 type-7; cap equals winsorize", () => {
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100];
    const valid = values.map(() => true);
    const iqr = fitOutlierIqr(ex, values, valid);
    expect(iqr.iqrMult).toBe(1.5);
    const flags = detectOutliers(ex, values, valid, iqr);
    expect(flags[9]).toBe(true);

    const capped = applyOutlierAction(ex, values, valid, flags, "cap", iqr);
    const wins = applyOutlierAction(ex, values, valid, flags, "winsorize", iqr);
    expect(capped.values).toEqual(wins.values);
    expect(capped.values[9]).toBeCloseTo(iqr.hi, 12);

    const pct = fitOutlierPercentile(ex, values, valid);
    expect(pct.pLo).toBe(0.01);
    expect(pct.pHi).toBe(0.99);
    const pf = detectOutliers(ex, values, valid, pct);
    expect(pf[9]).toBe(true);
  });
});
