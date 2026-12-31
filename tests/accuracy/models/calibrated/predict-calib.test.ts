import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  reliabilityCurve,
  FACTORY_CALIB_BINS,
} from "../../../../src/engine/metrics-calib-api";
import { brierScore, logLossBinary } from "../../../../src/engine/metrics-api";
import { featureErrors } from "../../../../src/predictions/schema";
import { createDataset } from "../../../../src/dataset/canonical";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function close(a: number, b: number, abs = 1e-10, rel = 1e-9): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("calibration curves", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("reliability equal-width factory bins; empty omitted and counted", () => {
    // Perfect calibration on two masses at 0.2 and 0.8
    const y = [0, 0, 0, 0, 1, 1, 1, 1];
    const p = [0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8];
    const curve = reliabilityCurve(ex, y, p, {
      nBins: FACTORY_CALIB_BINS,
      strategy: "equal_width",
    });
    expect(curve.nBinsRequested).toBe(10);
    expect(curve.emptyBinsOmitted).toBeGreaterThan(0);
    expect(curve.bins.length).toBe(curve.nonEmptyBins);
    expect(curve.bins.length).toBe(2);
    const low = curve.bins.find((b) => b.meanPredicted < 0.5)!;
    const high = curve.bins.find((b) => b.meanPredicted > 0.5)!;
    close(low.fractionPositive, 0);
    close(high.fractionPositive, 1);
  });

  it("Brier and log loss accompany the curve", () => {
    const y = [0, 1, 0, 1];
    const p = [0.1, 0.9, 0.2, 0.8];
    const b = brierScore(ex, y, p);
    const ll = logLossBinary(ex, y, p);
    expect(b).toBeGreaterThan(0);
    expect(ll).toBeGreaterThan(0);
  });

  it("quantile strategy produces non-empty bins", () => {
    const y = Array.from({ length: 20 }, (_, i) => (i < 10 ? 0 : 1));
    const p = Array.from({ length: 20 }, (_, i) => (i + 0.5) / 20);
    const curve = reliabilityCurve(ex, y, p, {
      nBins: 5,
      strategy: "quantile",
    });
    expect(curve.nonEmptyBins).toBeGreaterThan(0);
    expect(curve.bins.length).toBe(curve.nonEmptyBins);
  });
});

describe("a prediction without the columns of the model is refused", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("refuses when required features are missing", async () => {
    const ds = await createDataset({
      id: "t",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "c1",
            name: "x1",
            storedType: "Float",
            identifierLike: false,
          },
          values: [0, 1],
          valid: [true, true],
        },
      ],
      rowIds: ["r000000001", "r000000002"],
    });
    expect(featureErrors(ds, ["x1", "x2"])).toEqual(['Column "x2" is missing.']);
  });
});
