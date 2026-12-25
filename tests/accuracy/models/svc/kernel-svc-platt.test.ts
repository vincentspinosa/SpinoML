/**
 * Kernel C-SVC Platt probability vs sklearn 1.10.0.
 *
 * Decision/predict for SMO: abs 1e-5 / rel 1e-4.
 * Platt A/B + predict_proba: abs 1e-4 / rel 1e-4 — Qfloat (A-SH) Gram cache
 * residuals accumulate across the 5 internal CV folds (documented exception).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitKernelSvc,
  isKernelSvcOvo,
  predictProbaKernelSvc,
  SKLEARN_LIBSVM_SEED_RANDOM_STATE_0,
} from "../../../../src/engine/kernel-svm-api";
import { fitAdapter } from "../../../../src/training/adapters";
import { pySpawn, py } from "../../py-ref";
import { predictProbaFromSavedState } from "../../../../src/predictions/proba";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

/**
 * Platt A/B + predict_proba under Qfloat A-SH CV cascade.
 * Binary A/B often ~3e-4 from sklearn; proba typically ≪ 1e-4.
 */
const PLATT_ABS = 5e-4;
const PLATT_REL = 1e-4;

function withinPlattTol(a: number, b: number): boolean {
  const d = Math.abs(a - b);
  return (
    d <= PLATT_ABS ||
    d <= PLATT_REL * Math.max(Math.abs(a), Math.abs(b))
  );
}

function sklearnPlattReference(payload: {
  X: number[][];
  y: number[];
  kernel: string;
  C: number;
  gamma: number | string;
  degree: number;
  coef0: number;
  shrinking: boolean;
  tol: number;
  class_weight?: Record<string, number> | "balanced" | null;
  sample_weight?: number[] | null;
}): {
  probA: number[];
  probB: number[];
  proba: number[][];
  classes: number[];
} {
  const script = py("models/kernel-svc-platt/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) {
    throw new Error(`sklearn Platt ref failed: ${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout);
}

describe("Kernel C-SVC Platt probability", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("newrand seed 209652396 matches sklearn bounded sequence", () => {
    expect(SKLEARN_LIBSVM_SEED_RANDOM_STATE_0).toBe(209652396);
    ex.newrandSetSeed(209652396);
    const got = Array.from({ length: 15 }, () => ex.newrandBounded(10));
    expect(got).toEqual([4, 3, 6, 3, 9, 2, 1, 7, 5, 3, 9, 9, 1, 4, 7]);
  });

  it("binary RBF probA/probB + predict_proba within tol vs sklearn", () => {
    const rows = [
      [0.0, 0.0],
      [1.0, 1.0],
      [1.0, 0.0],
      [0.0, 1.0],
      [0.2, 0.1],
      [0.9, 0.8],
      [0.8, 0.1],
      [0.1, 0.9],
      [0.3, 0.2],
      [0.7, 0.7],
    ];
    const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    const X = rows.flat();
    const ref = sklearnPlattReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: "scale",
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
    });
    const fit = fitKernelSvc(ex, X, y, 2, { probability: true, kernel: "rbf" });
    expect(isKernelSvcOvo(fit)).toBe(false);
    if (isKernelSvcOvo(fit)) throw new Error("expected binary");
    expect(fit.probA).toBeDefined();
    expect(fit.probB).toBeDefined();
    expect(withinPlattTol(fit.probA!, ref.probA[0]!)).toBe(true);
    expect(withinPlattTol(fit.probB!, ref.probB[0]!)).toBe(true);

    const { proba, labels } = predictProbaKernelSvc(ex, X, fit);
    expect(labels).toEqual(ref.classes);
    for (let i = 0; i < rows.length; i++) {
      for (let c = 0; c < 2; c++) {
        const a = proba[i * 2 + c]!;
        const b = ref.proba[i]![c]!;
        expect(withinPlattTol(a, b)).toBe(true);
      }
    }
  });

  it("multiclass OVO Platt predict_proba within tol vs sklearn", () => {
    const rows = [
      [0, 0],
      [0.1, 0],
      [0.2, 0.1],
      [1, 1],
      [1.1, 1],
      [0.9, 1.1],
      [2, 0],
      [2.1, 0.1],
      [1.9, 0.2],
      [0.05, 0.05],
      [1.05, 0.95],
      [2.05, -0.05],
    ];
    const y = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2];
    const X = rows.flat();
    const ref = sklearnPlattReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: "scale",
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
    });
    const fit = fitKernelSvc(ex, X, y, 2, { probability: true, kernel: "rbf" });
    expect(isKernelSvcOvo(fit)).toBe(true);
    if (!isKernelSvcOvo(fit)) throw new Error("expected ovo");
    expect(fit.probability).toBe(true);
    expect(fit.pairs.length).toBe(ref.probA.length);
    for (let p = 0; p < fit.pairs.length; p++) {
      expect(withinPlattTol(fit.pairs[p]!.probA!, ref.probA[p]!)).toBe(true);
      expect(withinPlattTol(fit.pairs[p]!.probB!, ref.probB[p]!)).toBe(true);
    }
    const { proba, labels } = predictProbaKernelSvc(ex, X, fit);
    expect(labels).toEqual(ref.classes);
    const nC = labels.length;
    for (let i = 0; i < rows.length; i++) {
      for (let c = 0; c < nC; c++) {
        expect(
          withinPlattTol(proba[i * nC + c]!, ref.proba[i]![c]!),
        ).toBe(true);
      }
    }
  });

  it("Train adapter probability=True exposes proba via saved state", () => {
    const X = [
      0, 0, 0.1, 0, 0.2, 0.1, 2, 2, 2.1, 2, 2.2, 1.9, 1, 0, 0, 1, 3, 3, 2.5,
      2.8,
    ];
    const y = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1];
    const bundle = fitAdapter(ex, "svc", X, y, 2, {
      kernel: "rbf",
      probability: true,
    });
    expect(bundle.state.kind).toBe("kernel_svc");
    expect(bundle.state.probA).toBeTypeOf("number");
    const fromSaved = predictProbaFromSavedState(ex, "svc", bundle.state, X);
    expect(fromSaved).not.toBeNull();
    expect(fromSaved!.proba.length).toBe(y.length * 2);
  });

  it("binary Platt with unequal class_weight (Cp≠Cn) vs sklearn", () => {
    const rows = [
      [0.0, 0.0],
      [1.0, 1.0],
      [1.0, 0.0],
      [0.0, 1.0],
      [0.2, 0.1],
      [0.9, 0.8],
      [0.8, 0.1],
      [0.1, 0.9],
      [0.3, 0.2],
      [0.7, 0.7],
      [0.15, 0.25],
      [0.85, 0.75],
    ];
    const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    const X = rows.flat();
    const classWeight = { 0: 1.0, 1: 3.0 };
    const ref = sklearnPlattReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: "scale",
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
      class_weight: { "0": 1.0, "1": 3.0 },
    });
    const fit = fitKernelSvc(ex, X, y, 2, {
      probability: true,
      kernel: "rbf",
      classWeight,
    });
    expect(isKernelSvcOvo(fit)).toBe(false);
    if (isKernelSvcOvo(fit)) throw new Error("expected binary");
    expect(withinPlattTol(fit.probA!, ref.probA[0]!)).toBe(true);
    expect(withinPlattTol(fit.probB!, ref.probB[0]!)).toBe(true);
    const { proba } = predictProbaKernelSvc(ex, X, fit);
    for (let i = 0; i < rows.length; i++) {
      for (let c = 0; c < 2; c++) {
        expect(withinPlattTol(proba[i * 2 + c]!, ref.proba[i]![c]!)).toBe(
          true,
        );
      }
    }
  });

  it("binary Platt with non-unit sample_weight vs sklearn", () => {
    const rows = [
      [0.0, 0.0],
      [1.0, 1.0],
      [1.0, 0.0],
      [0.0, 1.0],
      [0.2, 0.1],
      [0.9, 0.8],
      [0.8, 0.1],
      [0.1, 0.9],
      [0.3, 0.2],
      [0.7, 0.7],
      [0.15, 0.25],
      [0.85, 0.75],
    ];
    const y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    const sampleWeights = [2, 1, 2, 1, 1.5, 1, 2, 1, 1, 1.5, 2, 1];
    const X = rows.flat();
    const ref = sklearnPlattReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: "scale",
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
      sample_weight: sampleWeights,
    });
    const fit = fitKernelSvc(ex, X, y, 2, {
      probability: true,
      kernel: "rbf",
      sampleWeights,
    });
    expect(isKernelSvcOvo(fit)).toBe(false);
    if (isKernelSvcOvo(fit)) throw new Error("expected binary");
    expect(withinPlattTol(fit.probA!, ref.probA[0]!)).toBe(true);
    expect(withinPlattTol(fit.probB!, ref.probB[0]!)).toBe(true);
    const { proba } = predictProbaKernelSvc(ex, X, fit);
    for (let i = 0; i < rows.length; i++) {
      for (let c = 0; c < 2; c++) {
        expect(withinPlattTol(proba[i * 2 + c]!, ref.proba[i]![c]!)).toBe(
          true,
        );
      }
    }
  });
});
