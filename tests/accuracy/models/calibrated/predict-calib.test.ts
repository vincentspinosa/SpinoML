import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  calibrationMetrics,
  reliabilityCurve,
  FACTORY_CALIB_BINS,
} from "../../../../src/engine/metrics-calib-api";
import { brierScore, logLossBinary } from "../../../../src/engine/metrics-api";
import {
  buildPredictionTable,
  predictionTableToCsv,
  checkPredictSchema,
  batchPredictDataset,
} from "../../../../src/predictions";
import { createDataset } from "../../../../src/dataset/canonical";
import { fitLogistic } from "../../../../src/engine/logistic-api";
import { buildModelFile } from "../../../../src/models/bundle";
import { predictFromBundle } from "../../../../src/training/session";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function close(a: number, b: number, abs = 1e-10, rel = 1e-9): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("MET-09 calibration", () => {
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
    const cal = calibrationMetrics(ex, y, p.flatMap((v) => [1 - v, v]), 2);
    expect(cal.curves.length).toBeGreaterThanOrEqual(1);
    close(cal.brier!, b);
    close(cal.logLoss!, ll);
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

describe("MET-15 prediction table + F-28", () => {
  it("always includes row_id; residual = truth − prediction", () => {
    const table = buildPredictionTable({
      rowIds: ["r000000001", "r000000002"],
      predictions: [1.5, 2.0],
      truth: [2.0, 2.0],
      taskKind: "regression",
    });
    expect(table.headers[0]).toBe("row_id");
    expect(table.headers).toContain("residual");
    expect(table.rows[0]![0]).toBe("r000000001");
    expect(Number(table.rows[0]![table.headers.indexOf("residual")])).toBeCloseTo(
      0.5,
    );
    const csv = predictionTableToCsv(table);
    expect(csv.startsWith("row_id,")).toBe(true);
  });

  it("confidence only when probabilities exist", () => {
    const withProba = buildPredictionTable({
      rowIds: ["r000000001"],
      predictions: [1],
      classLabels: [0, 1],
      probabilities: [0.3, 0.7],
      taskKind: "classification",
    });
    expect(withProba.headers).toContain("confidence");
    expect(withProba.headers).toContain("proba_0");
    expect(withProba.headers).toContain("proba_1");
    expect(Number(withProba.rows[0]!.at(-1))).toBeCloseTo(0.7);

    const noProba = buildPredictionTable({
      rowIds: ["r000000001"],
      predictions: [1],
      taskKind: "classification",
    });
    expect(noProba.headers).not.toContain("confidence");
  });
});

describe("Batch predict schema refusal", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("refuses when required features are missing (certain)", async () => {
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
    const check = checkPredictSchema(ds, ["x1", "x2"]);
    expect(check.ok).toBe(false);
    if (!check.ok) {
      expect(check.missingFeatures).toContain("x2");
      expect(check.reason).toMatch(/certain/i);
    }
  });

  it("batch predict exports row ids and refuses mismatch", async () => {
    // Fit tiny logistic on 2 features
    const X = [0, 0, 0, 1, 1, 0, 1, 1];
    const y = [0, 0, 1, 1];
    const fit = fitLogistic(ex, X, y, 2, 2, { C: 1, fitIntercept: true });
    const file = await buildModelFile({
      algorithmId: "logistic_regression",
      algorithmState: {
        kind: "generic",
        algorithmId: "logistic_regression",
        payload: { kind: "logistic", ...fit, labels: [0, 1] },
      },
      featureNames: ["x1", "x2"],
      targetName: "y",
      seed: "0",
      status: "fitted",
    });

    const good = await createDataset({
      id: "good",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "a",
            name: "x1",
            storedType: "Float",
            identifierLike: false,
          },
          values: [0, 1],
          valid: [true, true],
        },
        {
          meta: {
            id: "b",
            name: "x2",
            storedType: "Float",
            identifierLike: false,
          },
          values: [0, 1],
          valid: [true, true],
        },
        {
          meta: {
            id: "c",
            name: "extra",
            storedType: "Float",
            identifierLike: false,
          },
          values: [9, 9],
          valid: [true, true],
        },
      ],
      rowIds: ["r000000001", "r000000002"],
    });
    const ok = batchPredictDataset(ex, file, good);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.csv.startsWith("row_id,")).toBe(true);
      expect(ok.extraColumns).toContain("extra");
      expect(ok.nRows).toBe(2);
      const matX = [0, 0, 1, 1];
      const direct = predictFromBundle(ex, file, matX);
      expect(ok.table.rows.length).toBe(direct.length);
    }

    const bad = await createDataset({
      id: "bad",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "a",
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
    const refused = batchPredictDataset(ex, file, bad);
    expect(refused.ok).toBe(false);
    if (!refused.ok) expect(refused.reason).toMatch(/certain/i);
  });
});
