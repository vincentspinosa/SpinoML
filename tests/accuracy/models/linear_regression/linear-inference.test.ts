/** OLS / WLS inference vs statsmodels; Ridge LOO / GCV vs sklearn RidgeCV; Lasso / EN path + CV vs sklearn. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import "../../../../src/models/specs";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import { olsInference } from "../../../../src/engine/linear-inference-api";
import { enetPath } from "../../../../src/engine/enet-api";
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
const N = 70;
const P = 4;
const r = rng(21);
const g = () => r() + r() + r() + r() - 2;
const X = Array.from({ length: N }, () => Array.from({ length: P }, () => g() * 2));
X.forEach((row) => (row[3] = row[0]! * 0.6 + g() * 0.3)); // some collinearity
const Y = X.map((x) => 1.5 + 2 * x[0]! - x[1]! + 0.1 * x[2]! + g() * (1 + Math.abs(x[1]!))); // heteroskedastic
const W = X.map((x) => 1 / (1 + Math.abs(x[1]!)));
const Xf = X.flat();

const near0 = (a: number[], b: number[], tol: number, msg: string) => {
  expect(a.length, msg).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i]!), `${msg}[${i}] ${v} vs ${b[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b[i]!))));
};

const HEAD = py("models/linear-inference/01.py");

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("linear model inference and alpha selection", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  it("OLS and WLS inference = statsmodels (SE, t, p, CI, HC0–HC3, R², F, log-likelihood, AIC/BIC, condition number)", () => {
    for (const weighted of [false, true]) {
      for (const intercept of [true, false]) {
        const inf = olsInference(ex, Xf, Y, P, ["a", "b", "c", "d"], { intercept, ...(weighted ? { weights: W } : {}) });
        const e = pyRef<Record<string, number[] | number>>(
          HEAD +
            py("models/linear-inference/02.py"),
          { X, y: Y, w: W, intercept, weighted },
        );
        const tag = `${weighted ? "WLS" : "OLS"} intercept=${intercept}`;
        near(inf.coef, e.b as number[], 1e-9, `${tag} coef`);
        near(inf.se, e.se as number[], 1e-9, `${tag} se`);
        near(inf.t, e.t as number[], 1e-8, `${tag} t`);
        near(inf.pValues, e.p as number[], 1e-9, `${tag} p`);
        near(inf.ciLow, e.lo as number[], 1e-8, `${tag} ci low`);
        near(inf.ciHigh, e.hi as number[], 1e-8, `${tag} ci high`);
        near(inf.seHC.HC0, e.h0 as number[], 1e-9, `${tag} HC0`);
        near(inf.seHC.HC1, e.h1 as number[], 1e-9, `${tag} HC1`);
        near(inf.seHC.HC2, e.h2 as number[], 1e-9, `${tag} HC2`);
        near(inf.seHC.HC3, e.h3 as number[], 1e-9, `${tag} HC3`);
        near([inf.r2, inf.adjR2, inf.fStatistic!, inf.fPValue!, inf.logLik, inf.aic, inf.bic, inf.dfResid], [e.r2, e.ar2, e.f, e.fp, e.ll, e.aic, e.bic, e.dfr] as number[], 1e-9, `${tag} scalars`);
        if (!weighted) near([inf.conditionNumber], [e.cn as number], 1e-8, `${tag} condition number`);
      }
    }
    // Rank-deficient design: refused, not silently wrong.
    const dup = X.map((x) => [x[0]!, x[0]! * 2]).flat();
    expect(() => olsInference(ex, dup, Y, 2, ["a", "b"])).toThrow(/not identified/);
  });

  it("Ridge: exact LOO α selection = RidgeCV (alpha_, cv_results_); OLS spec stores inference", () => {
    const alphas = [0.01, 0.3, 3, 30, 300];
    const spec = getAlgorithm("ridge");
    const fit = spec.fit(ex, { X: Xf, y: Y, nFeatures: P, nRows: N, task: "regression" }, resolveAlgorithmParams(spec, { alphaSelection: "loo", alphas }));
    const info = spec.introspect!(ex, fit.state, ["a", "b", "c", "d"]) as { alpha: number; alphaPath: Array<{ looMse: number; df: number }> };
    const e = pyRef<{ a: number; loo: number[]; df: number[] }>(
      HEAD +
        py("models/linear-inference/03.py"),
      { X, y: Y, w: W, alphas },
    );
    expect(info.alpha).toBe(e.a);
    near(info.alphaPath.map((p) => p.looMse), e.loo, 1e-9, "LOO MSE");
    near(info.alphaPath.map((p) => p.df), e.df, 1e-10, "effective df");
    const ols = getAlgorithm("linear_regression");
    const of = ols.fit(ex, { X: Xf, y: Y, nFeatures: P, nRows: N, task: "regression", featureNames: ["a", "b", "c", "d"] }, resolveAlgorithmParams(ols));
    const oi = ols.introspect!(ex, of.state, ["a", "b", "c", "d"]) as { inference: { terms: string[]; pValues: number[] } };
    expect(oi.inference.terms).toEqual(["const", "a", "b", "c", "d"]);
  });

  it("Lasso / Elastic Net: warm-started path = sklearn enet_path; α by CV = LassoCV / ElasticNetCV", () => {
    for (const l1 of [1, 0.5]) {
      const pth = enetPath(ex, Xf, Y, P, { l1Ratio: l1, nAlphas: 20, tol: 1e-10, maxIter: 100000 });
      const spec = getAlgorithm(l1 === 1 ? "lasso" : "elastic_net");
      const fit = spec.fit(ex, { X: Xf, y: Y, nFeatures: P, nRows: N, task: "regression" }, resolveAlgorithmParams(spec, { alphaSelection: "cv", nAlphas: 30, ...(l1 === 1 ? {} : { l1Ratio: l1 }), tol: 1e-10, maxIter: 100000 }));
      const info = spec.introspect!(ex, fit.state, ["a", "b", "c", "d"]) as { alpha: number; alphaPath: Array<{ alpha: number; cvMse: number }>; coefficients: Record<string, number> };
      const e = pyRef<{ al: number[]; coefs: number[][]; a: number; grid: number[]; mse: number[]; coef: number[] }>(
        HEAD +
          py("models/linear-inference/04.py"),
        { X, y: Y, w: W, l1 },
      );
      near(pth.alphas, e.al, 1e-12, `grid l1=${l1}`);
      pth.fits.forEach((f, t) => near(f.coef, e.coefs[t]!, 1e-6, `path coef l1=${l1} α#${t}`));
      near(info.alphaPath.map((p) => p.alpha), e.grid, 1e-12, `cv grid l1=${l1}`);
      near(info.alphaPath.map((p) => p.cvMse), e.mse, 1e-6, `cv mse l1=${l1}`);
      expect(info.alpha).toBeCloseTo(e.a, 12);
      near(Object.values(info.coefficients), e.coef, 1e-6, `cv coef l1=${l1}`);
    }
  });
});
