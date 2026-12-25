/**
 * Kernel C-SVC multiclass OVO vs sklearn 1.10.0.
 * Register tolerance: abs 1e-5 / rel 1e-4 on decision scores; exact predict.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  decisionKernelSvcModel,
  fitKernelSvc,
  gammaScale,
  isKernelSvcOvo,
  predictKernelSvc,
} from "../../../../src/engine/kernel-svm-api";
import { pySpawn, py } from "../../py-ref";
import { fitAdapter } from "../../../../src/training/adapters";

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

function sklearnOvoReference(payload: {
  X: number[][];
  y: number[];
  kernel: string;
  C: number;
  gamma: number;
  degree: number;
  coef0: number;
  shrinking: boolean;
  tol: number;
  shape: "ovr" | "ovo";
}): {
  predictions: number[];
  decision: number[][];
  classes: number[];
} {
  const script = py("models/kernel-svc-ovo/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) {
    throw new Error(`sklearn OVO ref failed: ${r.stderr || r.stdout}`);
  }
  return JSON.parse(r.stdout);
}

describe("Kernel C-SVC multiclass OVO", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("RBF 3-class predict + ovr decision within 1e-5/1e-4 vs sklearn", () => {
    const rows = [
      [0, 0],
      [0.1, 0],
      [0.2, 0.1],
      [1, 1],
      [1.1, 1],
      [1.2, 0.9],
      [2, 0],
      [2.1, 0.1],
      [2.2, 0],
      [0, 2],
      [0.1, 2.1],
      [0.2, 1.9],
    ];
    const y = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2];
    const Xflat = rows.flat();
    const g = gammaScale(ex, Xflat, 2);
    const fit = fitKernelSvc(ex, Xflat, y, 2, {
      kernel: "rbf",
      C: 1,
      gamma: g,
      shrinking: true,
      tol: 1e-3,
      decisionFunctionShape: "ovr",
    });
    expect(isKernelSvcOvo(fit)).toBe(true);
    if (!isKernelSvcOvo(fit)) return;
    expect(fit.pairs).toHaveLength(3);
    expect(fit.classes).toEqual([0, 1, 2]);

    const pred = predictKernelSvc(ex, Xflat, fit);
    const decFlat = decisionKernelSvcModel(ex, Xflat, fit);
    const ref = sklearnOvoReference({
      X: rows,
      y,
      kernel: "rbf",
      C: 1,
      gamma: g,
      degree: 3,
      coef0: 0,
      shrinking: true,
      tol: 1e-3,
      shape: "ovr",
    });
    expect(pred).toEqual(ref.predictions);
    expect(fit.classes).toEqual(ref.classes);
    for (let i = 0; i < rows.length; i++) {
      for (let c = 0; c < 3; c++) {
        expect(
          withinTol(decFlat[i * 3 + c]!, ref.decision[i]![c]!),
        ).toBe(true);
      }
    }
  });

  it("poly and sigmoid multiclass match sklearn predictions", () => {
    const rng = (seed: number) => {
      let s = seed >>> 0;
      return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 0x100000000;
      };
    };
    for (const kernel of ["poly", "sigmoid"] as const) {
      const rand = rng(kernel === "poly" ? 41 : 43);
      const rows: number[][] = [];
      const y: number[] = [];
      for (let i = 0; i < 24; i++) {
        rows.push([rand() * 2 - 1, rand() * 2 - 1]);
        y.push(i % 3);
      }
      const Xflat = rows.flat();
      const g = gammaScale(ex, Xflat, 2);
      const fit = fitKernelSvc(ex, Xflat, y, 2, {
        kernel,
        C: 1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
      });
      const pred = predictKernelSvc(ex, Xflat, fit);
      const ref = sklearnOvoReference({
        X: rows,
        y,
        kernel,
        C: 1,
        gamma: g,
        degree: 3,
        coef0: 0,
        shrinking: false,
        tol: 1e-3,
        shape: "ovr",
      });
      expect(pred).toEqual(ref.predictions);
      const dec = decisionKernelSvcModel(ex, Xflat, fit);
      for (let i = 0; i < rows.length; i++) {
        for (let c = 0; c < 3; c++) {
          expect(withinTol(dec[i * 3 + c]!, ref.decision[i]![c]!)).toBe(true);
        }
      }
    }
  });

  it("Train adapter wires multiclass kernel SVC OVO", () => {
    const X = [
      0, 0, 0.1, 0, 1, 1, 1.1, 1, 2, 0, 2.1, 0.1, 0, 2, 0.1, 2.1, 1.5, 1.5,
    ];
    const y = [0, 0, 1, 1, 2, 2, 0, 1, 2];
    const bundle = fitAdapter(ex, "svc", X, y, 2, { kernel: "rbf" });
    expect(bundle.state.kind).toBe("kernel_svc_ovo");
    const pred = bundle.predict(ex, X);
    expect(pred.every((v) => v === 0 || v === 1 || v === 2)).toBe(true);
  });
});
