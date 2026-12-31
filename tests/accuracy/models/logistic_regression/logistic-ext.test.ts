/** Logistic regression: weights, class weights, penalty none / l1 / elasticnet (vs sklearn), Wald inference (vs statsmodels). */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitLogistic } from "../../../../src/engine/logistic-api";
import "../../../../src/models/specs";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import { pyRef, py } from "../../py-ref";
import { recordNear } from "../../validation-record";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const N = 120;
const P = 4;
const r = rng(5);
const g = () => r() + r() + r() + r() - 2;
const X = Array.from({ length: N }, () => Array.from({ length: P }, () => g() * 1.5));
const eta = X.map((x) => 0.4 + 1.2 * x[0]! - 0.8 * x[1]! + 0.05 * x[2]!);
const YB = eta.map((e) => (r() < 1 / (1 + Math.exp(-e)) ? 1 : 0));
const YM = X.map((x, i) => (eta[i]! + g() > 1 ? 2 : x[3]! > 0 ? 1 : 0));
const W = X.map(() => 0.2 + 2 * r());
const Xf = X.flat();

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const HEAD = py("models/logistic-ext/01.py");
const ref = (script: string) => pyRef<Record<string, number[]>>(HEAD + script, { X, yb: YB, ym: YM, w: W });
const flat = (f: { coef: number[]; intercept: number[] }) => [...f.coef, ...f.intercept];

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("logistic regression extensions", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  it("L-BFGS with sample weights, balanced class weights and no penalty = sklearn", () => {
    const e = ref(py("models/logistic-ext/02.py"));
    near(flat(fitLogistic(ex, Xf, YB, P, 2, { C: 0.7, tol: 1e-10, maxIter: 10000, sampleWeights: W })), e.wb!, 1e-5, "weighted binary");
    near(flat(fitLogistic(ex, Xf, YM, P, 3, { C: 0.7, tol: 1e-10, maxIter: 10000, sampleWeights: W })), e.wm!, 1e-5, "weighted multinomial");
    near(flat(fitLogistic(ex, Xf, YM, P, 3, { C: 0.7, tol: 1e-10, maxIter: 10000, classWeight: "balanced" })), e.cb!, 1e-5, "balanced multinomial");
    near(flat(fitLogistic(ex, Xf, YB, P, 2, { penalty: "none", tol: 1e-10, maxIter: 10000 })), e.nb!, 1e-5, "no penalty");
  });

  it("L1 and Elastic Net (proximal gradient) = sklearn saga at tight tolerance", () => {
    const e = ref(py("models/logistic-ext/03.py"));
    const l1b = fitLogistic(ex, Xf, YB, P, 2, { penalty: "l1", C: 0.2, tol: 1e-10, maxIterProx: 200000 });
    expect(l1b.converged).toBe(true);
    near(flat(l1b), e.l1b!, 1e-5, "L1 binary");
    expect(l1b.coef.filter((c) => c === 0).length).toBe(e.l1b!.slice(0, P).filter((c) => Math.abs(c) < 1e-8).length);
    near(flat(fitLogistic(ex, Xf, YM, P, 3, { penalty: "elasticnet", l1Ratio: 0.6, C: 0.3, tol: 1e-10, maxIterProx: 200000 })), e.enm!, 1e-5, "EN multinomial");
    near(flat(fitLogistic(ex, Xf, YB, P, 2, { penalty: "l1", C: 0.2, tol: 1e-10, maxIterProx: 200000, sampleWeights: W })), e.l1w!, 1e-5, "L1 weighted");
  });

  it("Wald inference of an unpenalized binary model = statsmodels Logit; threshold moves predictions", () => {
    const spec = getAlgorithm("logistic_regression");
    const fit = spec.fit(ex, { X: Xf, y: YB, nFeatures: P, nRows: N, task: "binary", nClasses: 2, featureNames: ["a", "b", "c", "d"] }, resolveAlgorithmParams(spec, { penalty: "none", tol: 1e-10, maxIter: 10000 }));
    const info = spec.introspect!(ex, fit.state, ["a", "b", "c", "d"]) as { inference: { se: number[]; pValues: number[]; ciLow: number[]; ciHigh: number[]; oddsRatioCiLow: number[] } };
    const e = pyRef<Record<string, number[]>>(
      HEAD + py("models/logistic-ext/04.py"),
      { X, yb: YB, ym: YM, w: W },
    );
    near(info.inference.se, e.se!, 1e-5, "se");
    near(info.inference.pValues, e.p!, 1e-5, "p");
    near(info.inference.ciLow, e.lo!, 1e-5, "ci low");
    near(info.inference.ciHigh, e.hi!, 1e-5, "ci high");
    near(info.inference.oddsRatioCiLow, e.orl!, 1e-5, "OR ci low");
    const pen = spec.fit(ex, { X: Xf, y: YB, nFeatures: P, nRows: N, task: "binary", nClasses: 2 }, resolveAlgorithmParams(spec));
    expect(spec.introspect!(ex, pen.state, ["a", "b", "c", "d"]).inferenceNote).toMatch(/unpenalized/);
    const lo = spec.fit(ex, { X: Xf, y: YB, nFeatures: P, nRows: N, task: "binary", nClasses: 2 }, resolveAlgorithmParams(spec, { threshold: 0.2 }));
    const p1 = spec.predict(ex, pen.state, Xf).predictions.filter((v) => v === 1).length;
    const p2 = spec.predict(ex, lo.state, Xf).predictions.filter((v) => v === 1).length;
    expect(p2).toBeGreaterThan(p1);
  });
});
