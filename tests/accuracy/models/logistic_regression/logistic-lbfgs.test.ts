/**
 * Logistic L-BFGS + multinomial + OVR vs sklearn 1.10.0.
 *
 * Proven: LinearModelLoss objective (avg CE + ½ l2 ‖W‖², l2=1/(C n)) and
 * the unique critical point under tight gtol. Default-tol iterate path is
 * not claimed identical to scipy L-BFGS-B (different line search).
 * lbfgs+ovr n>2 ≡ OneVsRestClassifier(LogisticRegression(solver="lbfgs")).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import { fitLogistic, predictLogistic } from "../../../../src/engine/logistic-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnLogistic(payload: Record<string, unknown>): {
  coef: number[][];
  intercept: number[];
  proba: number[][];
  pred: number[];
} {
  const script = py("models/logistic-lbfgs/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("Logistic L-BFGS / multinomial", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("binary lbfgs critical point matches sklearn (tight tol)", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
      [2, 1],
      [1, 2],
    ];
    const y = [0, 0, 0, 1, 1, 1];
    const X = rows.flat();
    const fit = fitLogistic(ex, X, y, 2, 2, {
      solver: "lbfgs",
      C: 1.0,
      tol: 1e-12,
      maxIter: 200,
    });
    const ref = sklearnLogistic({
      X: rows,
      y,
      Xq: rows,
      C: 1.0,
      tol: 1e-12,
      max_iter: 200,
    });
    expect(fit.coef.length).toBe(2);
    expect(Math.abs(fit.coef[0]! - ref.coef[0]![0]!)).toBeLessThan(1e-9);
    expect(Math.abs(fit.coef[1]! - ref.coef[0]![1]!)).toBeLessThan(1e-9);
    expect(Math.abs(fit.intercept[0]! - ref.intercept[0]!)).toBeLessThan(1e-9);
  });

  it("multinomial lbfgs coef + softmax proba match sklearn (tight tol)", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [2, 2],
      [3, 2],
      [2, 3],
      [0, 3],
      [1, 3],
      [0.5, 2.5],
    ];
    const y = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    const X = rows.flat();
    const fit = fitLogistic(ex, X, y, 2, 3, {
      solver: "lbfgs",
      multiClass: "multinomial",
      C: 1.0,
      tol: 1e-12,
      maxIter: 500,
    });
    expect(fit.multiClass).toBe("multinomial");
    const ref = sklearnLogistic({
      X: rows,
      y,
      Xq: rows.slice(0, 3),
      C: 1.0,
      tol: 1e-12,
      max_iter: 500,
    });
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 2; j++) {
        expect(
          Math.abs(fit.coef[k * 2 + j]! - ref.coef[k]![j]!),
        ).toBeLessThan(1e-8);
      }
      // Softmax intercept gauge: abs ~3e-8 vs scipy path (mean-centered match)
      expect(Math.abs(fit.intercept[k]! - ref.intercept[k]!)).toBeLessThan(
        1e-7,
      );
    }
    const { predictions, proba } = predictLogistic(
      ex,
      rows.slice(0, 3).flat(),
      fit,
    );
    expect(predictions).toEqual(ref.pred);
    for (let i = 0; i < 3; i++) {
      for (let k = 0; k < 3; k++) {
        expect(Math.abs(proba[i * 3 + k]! - ref.proba[i]![k]!)).toBeLessThan(
          1e-7,
        );
      }
    }
  });

  it("default-tol binary predicts same labels as sklearn", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
      [2, 1],
      [1, 2],
    ];
    const y = [0, 0, 0, 1, 1, 1];
    const fit = fitLogistic(ex, rows.flat(), y, 2, 2, {
      solver: "lbfgs",
      C: 1.0,
      tol: 1e-4,
      maxIter: 100,
    });
    const ref = sklearnLogistic({
      X: rows,
      y,
      Xq: rows,
      C: 1.0,
      tol: 1e-4,
      max_iter: 100,
    });
    const { predictions } = predictLogistic(ex, rows.flat(), fit);
    expect(predictions).toEqual(ref.pred);
  });

  it("lbfgs ovr n=3 matches OneVsRestClassifier(LogisticRegression(lbfgs))", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [2, 2],
      [3, 2],
      [2, 3],
      [0, 3],
      [1, 3],
      [0.5, 2.5],
    ];
    const y = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    const fit = fitLogistic(ex, rows.flat(), y, 2, 3, {
      solver: "lbfgs",
      multiClass: "ovr",
      C: 1.0,
      tol: 1e-12,
      maxIter: 500,
    });
    expect(fit.multiClass).toBe("ovr");
    expect(fit.solver).toBe("lbfgs");
    const ref = sklearnLogistic({
      mode: "ovr",
      X: rows,
      y,
      Xq: rows,
      C: 1.0,
      tol: 1e-12,
      max_iter: 500,
    });
    // Binary L-BFGS critical points: same objective; line-search path may differ
    // by ~1e-8 from sklearn's scipy L-BFGS-B (documented for binary/multinomial).
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 2; j++) {
        expect(
          Math.abs(fit.coef[k * 2 + j]! - ref.coef[k]![j]!),
        ).toBeLessThan(1e-7);
      }
      expect(Math.abs(fit.intercept[k]! - ref.intercept[k]!)).toBeLessThan(
        1e-7,
      );
    }
    const { predictions, proba } = predictLogistic(ex, rows.flat(), fit);
    expect(predictions).toEqual(ref.pred);
    for (let i = 0; i < rows.length; i++) {
      for (let k = 0; k < 3; k++) {
        expect(Math.abs(proba[i * 3 + k]! - ref.proba[i]![k]!)).toBeLessThan(
          1e-7,
        );
      }
    }
  });

  it(py("models/logistic-lbfgs/02.py"), () => {
    // Regression guard for the removed Newton–Cholesky default, which used a
    // 1/C penalty on the mean loss (n× too strong). Realistic n makes the
    // difference large; defaults must equal sklearn's defaults.
    const n = 1000;
    const rows: number[][] = [];
    const y: number[] = [];
    let s = 12345;
    const rnd = () => {
      s = (s * 1103515245 + 12345) % 2147483648;
      return s / 2147483648;
    };
    for (let i = 0; i < n; i++) {
      const a = rnd() * 4 - 2;
      const b = rnd() * 4 - 2;
      rows.push([a, b]);
      const z = 1.5 * a - 2.0 * b + (rnd() - 0.5) * 2;
      y.push(z > 1 ? 2 : z > -1 ? 1 : 0);
    }
    const fit = fitLogistic(ex, rows.flat(), y, 2, 3, { tol: 1e-10, maxIter: 1000 });
    expect(fit.solver).toBe("lbfgs");
    expect(fit.multiClass).toBe("multinomial");
    expect(fit.converged).toBe(true);
    const ref = sklearnLogistic({
      X: rows,
      y,
      Xq: rows.slice(0, 20),
      C: 1.0,
      tol: 1e-10,
      max_iter: 1000,
    });
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 2; j++) {
        expect(Math.abs(fit.coef[k * 2 + j]! - ref.coef[k]![j]!)).toBeLessThan(1e-6);
      }
    }
    const { predictions } = predictLogistic(ex, rows.slice(0, 20).flat(), fit);
    expect(predictions).toEqual(ref.pred);
  });

  it("binary at n=1000 matches sklearn coefficients (penalty 1/(C·n))", () => {
    const rows: number[][] = [];
    const y: number[] = [];
    let s = 777;
    const rnd = () => {
      s = (s * 1103515245 + 12345) % 2147483648;
      return s / 2147483648;
    };
    for (let i = 0; i < 1000; i++) {
      const a = rnd() * 4 - 2;
      const b = rnd() * 4 - 2;
      rows.push([a, b]);
      y.push(0.8 * a - 1.2 * b + (rnd() - 0.5) * 3 > 0 ? 1 : 0);
    }
    const fit = fitLogistic(ex, rows.flat(), y, 2, 2, { tol: 1e-10, maxIter: 1000 });
    const ref = sklearnLogistic({ X: rows, y, Xq: rows.slice(0, 5), C: 1.0, tol: 1e-10, max_iter: 1000 });
    expect(Math.abs(fit.coef[0]! - ref.coef[0]![0]!)).toBeLessThan(1e-6);
    expect(Math.abs(fit.coef[1]! - ref.coef[0]![1]!)).toBeLessThan(1e-6);
    expect(Math.abs(fit.intercept[0]! - ref.intercept[0]!)).toBeLessThan(1e-6);
  });

  it("reports non-convergence instead of hiding it", () => {
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
      [2, 1],
      [1, 2],
    ];
    const fit = fitLogistic(ex, rows.flat(), [0, 0, 0, 1, 1, 1], 2, 2, {
      tol: 1e-14,
      maxIter: 1,
    });
    expect(fit.converged).toBe(false);
  });

  it("rejects the removed newton-cholesky solver", () => {
    expect(() =>
      fitLogistic(ex, [0, 1, 2, 3], [0, 1], 2, 2, {
        solver: "newton-cholesky" as never,
      }),
    ).toThrow(/Unknown logistic solver/);
  });
});
