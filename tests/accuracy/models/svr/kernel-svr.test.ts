/**
 * Kernel ε-SVR SMO (libsvm-compatible, Qfloat f32 cache) vs sklearn 1.10.0.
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
  fitKernelSvr,
  gammaScale,
  predictKernelSvr,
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

function sklearnSvrReference(payload: {
  X: number[][];
  y: number[];
  kernel: string;
  C: number;
  epsilon: number;
  gamma: number;
  degree: number;
  coef0: number;
  shrinking: boolean;
  tol: number;
}): { predictions: number[]; n_iter: number } {
  const script = py("models/kernel-svr/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) {
    throw new Error(`sklearn SVR ref failed: ${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout);
}

describe("Kernel ε-SVR SMO (Qfloat exception)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("RBF ε-SVR predictions within 1e-5/1e-4 vs sklearn 1.10 (shrinking on)", () => {
    const rows: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < 24; i++) {
      const x = i / 23;
      rows.push([x, x * x]);
      y.push(2 * x - 0.5 * x * x + 0.05 * Math.sin(6 * x));
    }
    const Xflat = rows.flat();
    const g = gammaScale(ex, Xflat, 2);
    const fit = fitKernelSvr(ex, Xflat, y, 2, {
      kernel: "rbf",
      C: 1,
      epsilon: 0.1,
      gamma: g,
      shrinking: true,
      tol: 1e-3,
    });
    const ours = predictKernelSvr(ex, Xflat, fit);
    const ref = sklearnSvrReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      epsilon: 0.1,
      gamma: g,
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
    });
    expect(ours.length).toBe(ref.predictions.length);
    for (let i = 0; i < ours.length; i++) {
      expect(withinTol(ours[i]!, ref.predictions[i]!)).toBe(true);
    }
  });

  it("poly and sigmoid ε-SVR match sklearn within tolerance", () => {
    const rng = (seed: number) => {
      let s = seed >>> 0;
      return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 0x100000000;
      };
    };
    for (const kernel of ["poly", "sigmoid"] as const) {
      const rand = rng(kernel === "poly" ? 19 : 23);
      const rows: number[][] = [];
      const y: number[] = [];
      for (let i = 0; i < 20; i++) {
        const x0 = rand() * 2 - 1;
        const x1 = rand() * 2 - 1;
        rows.push([x0, x1]);
        y.push(0.7 * x0 - 0.3 * x1 + 0.1 * x0 * x1);
      }
      const Xflat = rows.flat();
      const g = gammaScale(ex, Xflat, 2);
      const fit = fitKernelSvr(ex, Xflat, y, 2, {
        kernel,
        C: 1,
        epsilon: 0.1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
      });
      const ours = predictKernelSvr(ex, Xflat, fit);
      const ref = sklearnSvrReference({
        X: rows,
        y,
        kernel,
        C: 1,
        epsilon: 0.1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
      });
      for (let i = 0; i < ours.length; i++) {
        expect(withinTol(ours[i]!, ref.predictions[i]!)).toBe(true);
      }
    }
  });

  it("exports kernel ε-SVR Wasm entry points", () => {
    expect(typeof ex.kernelSvrFit).toBe("function");
    expect(typeof ex.kernelSvrPredict).toBe("function");
    expect(typeof ex.kernelSvrScratchBytes).toBe("function");
    expect(ex.kernelSvrScratchBytes(10, 2)).toBeGreaterThan(
      ex.kernelSvcScratchBytes(10, 2),
    );
  });
});
