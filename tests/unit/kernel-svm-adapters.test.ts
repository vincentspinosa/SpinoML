/**
 * Train adapters → proven Wasm kernel SVC / ε-SVR SMO (SPI-37).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import {
  fitAdapter,
  predictFromSavedState,
} from "../../src/training/adapters";
import { runLeakSafeSession } from "../../src/training/session";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

async function dsFromCsv(text: string, id: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: id,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("Kernel SVM Train adapters", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("svc factory default (rbf) uses kernel_svc SMO state", () => {
    const X = [
      0, 0, 0.1, 0, 0.2, 0.1, 2, 2, 2.1, 2, 2.2, 1.9, 1, 0, 0, 1, 3, 3, 2.5,
      2.8,
    ];
    const y = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1];
    const bundle = fitAdapter(ex, "svc", X, y, 2, {});
    expect(bundle.state.kind).toBe("kernel_svc");
    expect(bundle.state.kernel).toBe("rbf");
    const pred = bundle.predict(ex, X);
    expect(pred).toHaveLength(10);
    expect(new Set(pred).size).toBeGreaterThanOrEqual(1);
  });

  it("svc kernel=linear still uses LIBLINEAR svc state", () => {
    const X = [0, 0, 0.1, 0, 2, 2, 2.1, 2];
    const y = [0, 0, 1, 1];
    const bundle = fitAdapter(ex, "svc", X, y, 2, { kernel: "linear" });
    expect(bundle.state.kind).toBe("svc");
    expect(Array.isArray(bundle.state.coef)).toBe(true);
  });

  it("svc kernel SMO multiclass uses OVO state", () => {
    const X = [0, 0, 0.1, 0, 1, 1, 1.1, 1, 2, 0, 2.1, 0.1];
    const y = [0, 0, 1, 1, 2, 2];
    const bundle = fitAdapter(ex, "svc", X, y, 2, { kernel: "rbf" });
    expect(bundle.state.kind).toBe("kernel_svc_ovo");
    expect((bundle.state.classes as number[]).length).toBe(3);
    expect((bundle.state.pairs as unknown[]).length).toBe(3);
    const pred = bundle.predict(ex, X);
    expect(pred).toHaveLength(6);
  });

  it("svr factory default (rbf) uses kernel_svr SMO state", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      const x = i / 19;
      X.push(x, x * x);
      y.push(2 * x - 0.3 * x * x);
    }
    const bundle = fitAdapter(ex, "svr", X, y, 2, {});
    expect(bundle.state.kind).toBe("kernel_svr");
    expect(bundle.state.kernel).toBe("rbf");
    expect(bundle.state.epsilon).toBe(0.1);
    const pred = bundle.predict(ex, X);
    expect(pred).toHaveLength(20);
    expect(pred.every((v) => Number.isFinite(v))).toBe(true);
  });

  it("svr kernel=linear uses LIBLINEAR svr state", () => {
    const X = [0, 1, 2, 3];
    const y = [0, 2, 4, 6];
    const bundle = fitAdapter(ex, "svr", X, y, 1, { kernel: "linear" });
    expect(bundle.state.kind).toBe("svr");
    expect(Array.isArray(bundle.state.coef)).toBe(true);
  });

  it("predictFromSavedState round-trips kernel_svc / kernel_svr", () => {
    const Xclf = [0, 0, 0.2, 0, 2, 2, 2.2, 2, 0.1, 0.1, 2.1, 1.9];
    const yclf = [0, 0, 1, 1, 0, 1];
    const clf = fitAdapter(ex, "svc", Xclf, yclf, 2, { kernel: "poly" });
    const fromSavedClf = predictFromSavedState(
      ex,
      "svc",
      clf.state,
      Xclf,
    );
    expect(fromSavedClf).toEqual(clf.predict(ex, Xclf));

    const Xreg = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5];
    const yreg = [0, 1, 2, 3, 4, 5, 6, 7];
    const reg = fitAdapter(ex, "svr", Xreg, yreg, 1, {
      kernel: "sigmoid",
      shrinking: false,
    });
    const fromSavedReg = predictFromSavedState(ex, "svr", reg.state, Xreg);
    expect(fromSavedReg).toEqual(reg.predict(ex, Xreg));
  });

  it("leakage-safe session uses kernel adapters end-to-end", async () => {
    const lines = ["x,y,label"];
    for (let i = 0; i < 30; i++) {
      const x = i / 29;
      lines.push(`${x},${2 * x},${i < 15 ? 0 : 1}`);
    }
    const ds = await dsFromCsv(lines.join("\n") + "\n", "adapt");
    const clf = await runLeakSafeSession(ex, ds, {
      algorithmId: "svc",
      featureRefs: ["x", "y"],
      targetRef: "label",
      kernel: "rbf",
    });
    expect(clf.algorithmState.kind).toBe("kernel_svc");
    expect(clf.predictionsTest.length).toBe(clf.nTest);

    const reg = await runLeakSafeSession(ex, ds, {
      algorithmId: "svr",
      featureRefs: ["x"],
      targetRef: "y",
      kernel: "rbf",
      epsilon: 0.1,
    });
    expect(reg.algorithmState.kind).toBe("kernel_svr");
    expect(reg.predictionsTest.every((v) => Number.isFinite(v))).toBe(true);
  });
});
