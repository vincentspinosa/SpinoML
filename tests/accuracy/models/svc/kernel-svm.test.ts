/**
 * Kernel SVC SMO (libsvm-compatible, Qfloat f32 cache) vs sklearn 1.10.0.
 * Register tolerance: abs 1e-5 / rel 1e-4 on iterative SVM predictions.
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
  decisionKernelSvc,
  fitKernelSvcBinary,
  gammaScale,
  predictKernelSvc,
} from "../../../../src/engine/kernel-svm-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

const ABS = 1e-5;
const REL = 1e-4;

function withinTol(a: number, b: number): boolean {
  const d = Math.abs(a - b);
  return d <= ABS || d <= REL * Math.max(Math.abs(a), Math.abs(b));
}

function sklearnReference(payload: {
  X: number[][];
  y: number[];
  kernel: string;
  C: number;
  gamma: number;
  degree: number;
  coef0: number;
  shrinking: boolean;
  tol: number;
}): { decision: number[]; predictions: number[]; n_iter: number } {
  const script = py("models/kernel-svm/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) {
    throw new Error(`sklearn ref failed: ${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout);
}

describe("Kernel SVC SMO (Qfloat exception)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("gamma scale is cancellation-free for a large mean (two-pass, sklearn X.var())", () => {
    // Values 1e8 + {0, 1, 2, 3}: true population variance 1.25. The former
    // one-pass E[x²] − E[x]² lost every digit here.
    const X = [1e8, 1e8 + 1, 1e8 + 2, 1e8 + 3];
    expect(gammaScale(ex, X, 2)).toBeCloseTo(1 / (2 * 1.25), 12);
    expect(gammaScale(ex, [5, 5, 5, 5], 2)).toBe(1);
  });

  it("gamma scale matches sklearn formula", () => {
    const X = [0, 0, 0.1, 0, 2, 2, 2.1, 2];
    expect(gammaScale(ex, X, 2)).toBeCloseTo(1 / (2 * (() => {
      const n = X.length;
      const mean = X.reduce((a, b) => a + b, 0) / n;
      return X.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
    })()), 12);
  });

  it("RBF binary decision within 1e-5/1e-4 vs sklearn 1.10 (shrinking on)", () => {
    const rows = [
      [0, 0],
      [0.1, 0],
      [0.2, 0.1],
      [2, 2],
      [2.1, 2],
      [2.2, 1.9],
      [1, 0],
      [0, 1],
      [3, 3],
      [2.5, 2.8],
    ];
    const y = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1];
    const Xflat = rows.flat();
    const g = gammaScale(ex, Xflat, 2);
    const fit = fitKernelSvcBinary(ex, Xflat, y, 2, {
      kernel: "rbf",
      C: 1,
      gamma: g,
      shrinking: true,
      tol: 1e-3,
    });
    const ours = decisionKernelSvc(ex, Xflat, fit);
    const ref = sklearnReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: g,
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
    });
    expect(ours.length).toBe(ref.decision.length);
    for (let i = 0; i < ours.length; i++) {
      expect(withinTol(ours[i]!, ref.decision[i]!)).toBe(true);
    }
    const pred = predictKernelSvc(ex, Xflat, fit);
    expect(pred).toEqual(ref.predictions);
  });

  it("poly and sigmoid binary match sklearn within tolerance", () => {
    const rng = (seed: number) => {
      let s = seed >>> 0;
      return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 0x100000000;
      };
    };
    for (const kernel of ["poly", "sigmoid"] as const) {
      const rand = rng(kernel === "poly" ? 7 : 11);
      const rows: number[][] = [];
      const y: number[] = [];
      for (let i = 0; i < 28; i++) {
        rows.push([rand() * 2 - 1, rand() * 2 - 1]);
        y.push(rand() > 0.5 ? 1 : 0);
      }
      if (new Set(y).size < 2) y[0] = 0;
      if (new Set(y).size < 2) y[1] = 1;
      const Xflat = rows.flat();
      const g = gammaScale(ex, Xflat, 2);
      const fit = fitKernelSvcBinary(ex, Xflat, y, 2, {
        kernel,
        C: 1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
      });
      const ours = decisionKernelSvc(ex, Xflat, fit);
      const ref = sklearnReference({
        X: rows,
        y,
        kernel,
        C: 1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
      });
      for (let i = 0; i < ours.length; i++) {
        expect(withinTol(ours[i]!, ref.decision[i]!)).toBe(true);
      }
    }
  });

  it("exports kernel SMO Wasm entry points", () => {
    expect(typeof ex.kernelSvcFitBinary).toBe("function");
    expect(typeof ex.kernelSvcDecision).toBe("function");
    expect(typeof ex.kernelSvcScratchBytes).toBe("function");
    expect(ex.kernelSvcScratchBytes(10, 2)).toBeGreaterThan(100);
  });
});
