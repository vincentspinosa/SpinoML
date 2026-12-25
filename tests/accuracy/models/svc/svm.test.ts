import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitSvc, predictSvc, fitSvr, predictSvr } from "../../../../src/engine/svm-api";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Linear SVC / SVR (LIBLINEAR dual CD)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers svc and svr", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("svc");
    expect(ids).toContain("svr");
  });

  it("SVC binary squared_hinge separates two blobs", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push(i * 0.03, 0.1);
      y.push(0);
      X.push(2 + i * 0.03, 0.1);
      y.push(1);
    }
    const fit = fitSvc(ex, X, y, 2, {
      C: 1.0,
      loss: "squared_hinge",
      maxIter: 500,
      tol: 1e-4,
    });
    expect(fit.binary).toBe(true);
    const { predictions } = predictSvc(ex, [0.05, 0.1, 2.5, 0.1], fit);
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
  });

  it("SVC OVR three-class argmax of decision scores", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 15; i++) {
      X.push(i * 0.02, 0);
      y.push(0);
      X.push(3 + i * 0.02, 0);
      y.push(1);
      X.push(6 + i * 0.02, 0);
      y.push(2);
    }
    const fit = fitSvc(ex, X, y, 2, { C: 1.0, maxIter: 800 });
    expect(fit.binary).toBe(false);
    expect(fit.nClasses).toBe(3);
    const { predictions } = predictSvc(ex, [0.05, 0, 3.1, 0, 6.1, 0], fit);
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
    expect(predictions[2]).toBe(2);
  });

  it("SVC hinge loss also separates", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      X.push(-1 - i * 0.05, 0);
      y.push(-1);
      X.push(1 + i * 0.05, 0);
      y.push(1);
    }
    const fit = fitSvc(ex, X, y, 2, {
      C: 1.0,
      loss: "hinge",
      maxIter: 500,
    });
    const { predictions } = predictSvc(ex, [-1.5, 0, 1.5, 0], fit);
    expect(predictions[0]).toBe(-1);
    expect(predictions[1]).toBe(1);
  });

  it("SVR linear recovers slope on noisy line", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x0 = i / 39;
      X.push(x0, 0);
      y.push(2.5 * x0 + 0.01 * ((i % 5) - 2));
    }
    const fit = fitSvr(ex, X, y, 2, {
      C: 10,
      epsilon: 0.05,
      maxIter: 1000,
      tol: 1e-4,
    });
    expect(Math.abs(fit.coef[0]!)).toBeGreaterThan(1.5);
    const pred = predictSvr(ex, X, fit);
    let mae = 0;
    for (let i = 0; i < y.length; i++) mae += Math.abs(pred[i]! - y[i]!);
    mae /= y.length;
    expect(mae).toBeLessThan(0.35);
  });
});
