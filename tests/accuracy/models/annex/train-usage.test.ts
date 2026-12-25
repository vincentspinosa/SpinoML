import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { scanDataset } from "../../../../src/preprocessing/import/scan";
import { commitScan } from "../../../../src/preprocessing/import/commit";
import {
  runLeakSafeSession,
  sessionToSpinoml,
  spinomlToText,
  parseModelFile,
  predictFromBundle,
  TRAIN_CATALOG,
} from "../../../../src/training/session";
import { DEFAULT_ID_COLUMN_POLICY } from "../../../../src/preprocessing/import/id-policy";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

async function dsFromCsv(text: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: "train-usage",
    raggedPolicy: "reject",
    idColumnPolicy: DEFAULT_ID_COLUMN_POLICY,
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("Train / usage path", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("ID policy factory remains do_not_delete", () => {
    expect(DEFAULT_ID_COLUMN_POLICY).toBe("do_not_delete");
  });

  it("exposes all 24 catalogue algorithms (23 + calibrated)", () => {
    expect(TRAIN_CATALOG).toHaveLength(24);
    const ids = new Set(TRAIN_CATALOG.map((c) => c.algorithmId));
    expect(ids.has("lasso")).toBe(true);
    expect(ids.has("gaussian_mixture")).toBe(true);
    expect(ids.has("pca")).toBe(true);
  });

  it("leakage-safe linear fit + metrics + .spinoml round-trip", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      lines.push(`${x},${2 * x + 0.1}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n");
    const result = await runLeakSafeSession(ex, ds, {
      algorithmId: "linear_regression",
      featureRefs: ["x"],
      targetRef: "y",
    });
    expect(result.nTrain).toBe(32);
    expect(result.nTest).toBe(8);
    const testR2 = result.testMetrics.find((m) => m.name === "r2");
    expect(testR2!.value).toBeGreaterThan(0.9);

    const file = await sessionToSpinoml(result);
    const text = await spinomlToText(file);
    const loaded = await parseModelFile(text, "linear_regression.spinoml");
    expect(loaded.payloadDigest).toBe(file.payloadDigest);
    expect(loaded.manifest.algorithmId).toBe("linear_regression");

    const pred = predictFromBundle(ex, loaded, [0, 0.5, 1]);
    expect(pred).toHaveLength(3);
    expect(Math.abs(pred[1]! - 1.1)).toBeLessThan(0.15);
  });

  it("refuses pickle-named loads", async () => {
    await expect(
      parseModelFile("{}", "model.pkl"),
    ).rejects.toThrow(/Pickle/);
  });

  it("refuses digest tampering", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 20; i++) lines.push(`${i},${i}`);
    const ds = await dsFromCsv(lines.join("\n") + "\n");
    const result = await runLeakSafeSession(ex, ds, {
      algorithmId: "ridge",
      featureRefs: ["x"],
      targetRef: "y",
      alpha: 0.1,
    });
    const file = await sessionToSpinoml(result);
    file.payloadDigest = "0".repeat(64);
    const text = JSON.stringify(file);
    await expect(parseModelFile(text, "ridge.spinoml")).rejects.toThrow(
      /payloadDigest/,
    );
  });

  it("logistic + .spinoml round-trip", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 40; i++) {
      lines.push(`${i},${i % 2}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n");
    const result = await runLeakSafeSession(ex, ds, {
      algorithmId: "logistic_regression",
      featureRefs: ["x"],
      targetRef: "y",
    });
    expect(result.metricKind).toBe("classification");
    const file = await sessionToSpinoml(result);
    const loaded = await parseModelFile(
      await spinomlToText(file),
      "logistic_regression.spinoml",
    );
    expect(loaded.manifest.algorithmId).toBe("logistic_regression");
    const pred = predictFromBundle(ex, loaded, [0, 1, 2]);
    expect(pred).toHaveLength(3);
  });

  it("kmeans unsupervised session fits train-only", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 30; i++) {
      lines.push(`${i % 3},${(i * 2) % 5}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n");
    const result = await runLeakSafeSession(ex, ds, {
      algorithmId: "kmeans",
      featureRefs: ["x", "y"],
      targetRef: null,
      nClusters: 3,
    });
    expect(result.metricKind).toBe("unsupervised");
    expect(result.nTrain).toBe(24);
    expect(result.predictionsTest.length).toBe(result.nTest);
  });
});
