import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as pre from "../../../../src/engine/preprocess-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Wasm preprocessing kernels", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    const wasm = fs.readFileSync(
      path.join(repoRoot, "build/spinoml-engine.wasm"),
    );
    const status = await instantiateEngine(wasm);
    if (!status.ok) throw new Error(status.causes.join("; "));
    exports = status.exports;
  });

  it("standard scaler uses population std (ddof=0)", () => {
    const values = [1, 2, 3];
    const valid = [true, true, true];
    const fit = pre.fitStandard(exports, values, valid);
    expect(fit.params[0]).toBeCloseTo(2, 12);
    // pop var = ((-1)^2+(0)^2+(1)^2)/3 = 2/3; std = sqrt(2/3)
    expect(fit.params[1]).toBeCloseTo(Math.sqrt(2 / 3), 12);
    const out = pre.transformCenterScale(
      exports,
      values,
      valid,
      fit.params[0]!,
      fit.params[1]!,
    );
    expect(out.values[1]).toBeCloseTo(0, 12);
  });

  it("minmax [0,1]; constant column → range low (sklearn MinMaxScaler)", () => {
    const fit = pre.fitMinMax(exports, [10, 20, 30], [true, true, true]);
    const out = pre.transformMinMax(
      exports,
      [10, 20, 30],
      [true, true, true],
      fit.params[0]!,
      fit.params[1]!,
      0,
      1,
    );
    expect(out.values).toEqual([0, 0.5, 1]);

    const cfit = pre.fitMinMax(exports, [5, 5, 5], [true, true, true]);
    expect(cfit.constant).toBe(true);
    const cout = pre.transformMinMax(
      exports,
      [5, 5, 5],
      [true, true, true],
      cfit.params[0]!,
      cfit.params[1]!,
      0,
      1,
    );
    expect(cout.values).toEqual([0, 0, 0]);
  });

  it("robust uses type-7 median and IQR", () => {
    const values = [1, 2, 3, 4, 5];
    const fit = pre.fitRobust(exports, values, values.map(() => true));
    expect(fit.params[0]).toBe(3); // median
    expect(fit.params[1]).toBe(2); // Q75=4, Q25=2
  });

  it("decimal scaling exponent = smallest j with max|x|/10^j < 1", () => {
    const fit = pre.fitDecimalScale(
      exports,
      [12, -99, 3],
      [true, true, true],
    );
    expect(fit.params[0]).toBe(2);
    // Exact power of ten: max|x| = 100 → j = 3 (100/1000 < 1), not 2.
    const exact = pre.fitDecimalScale(exports, [100, -5], [true, true]);
    expect(exact.params[0]).toBe(3);
    const small = pre.fitDecimalScale(exports, [0.05, 0.01], [true, true]);
    expect(small.params[0]).toBe(-1);
    // Subnormal maximum: 10^j is not representable, the exponent is.
    const sub = pre.fitDecimalScale(exports, [5e-324], [true]);
    expect(sub.params[0]).toBe(-323);
    expect(pre.transformDivPow10(exports, [5e-324], [true], -323).values[0]).toBeCloseTo(0.494065645841246, 14);
  });

  it("pareto scale is mean / sqrt(popStd)", () => {
    const values = [1, 2, 3];
    const fit = pre.fitPareto(exports, values, [true, true, true]);
    const std = Math.sqrt(2 / 3);
    expect(fit.params[0]).toBeCloseTo(2, 12);
    expect(fit.params[1]).toBeCloseTo(Math.sqrt(std), 12);
  });

  it("impute mean and median (type-7)", () => {
    const values = [1, 0, 3, 0];
    const valid = [true, false, true, false];
    expect(pre.fitImputeStat(exports, values, valid, "mean")).toBe(2);
    // finite [1,3] median type-7 = 2
    expect(pre.fitImputeStat(exports, values, valid, "median")).toBe(2);
    const out = pre.transformImpute(exports, values, valid, 2);
    expect(out.values).toEqual([1, 2, 3, 2]);
    expect(out.indicator).toEqual([false, true, false, true]);
  });

  it("log of non-positive → missing (per value); log1p/sqrt domains", () => {
    const log = pre.transformUnary(exports, [0, -1, Math.E], [true, true, true], "log");
    expect(log.valid).toEqual([false, false, true]);
    expect(log.values[2]).toBe(1);
    expect(pre.transformUnary(exports, [8, 1000], [true, true], "log2").values[0]).toBe(3);
    expect(pre.transformUnary(exports, [1000], [true], "log10").values[0]).toBe(3);
    expect(pre.transformUnary(exports, [1e-17], [true], "log1p").values[0]).toBe(1e-17);
    expect(pre.transformUnary(exports, [-4], [true], "sqrt").valid[0]).toBe(false);
    const log1p = pre.transformUnary(exports, [0], [true], "log1p");
    expect(log1p.values[0]).toBeCloseTo(0, 12);
    const sqrt = pre.transformUnary(exports, [4], [true], "sqrt");
    expect(sqrt.values[0]).toBe(2);
  });

  it("forward/backward fill and linear interpolate", () => {
    const values = [1, 0, 0, 4];
    const valid = [true, false, false, true];
    const ff = pre.forwardFill(exports, values, valid);
    expect(ff.values).toEqual([1, 1, 1, 4]);
    expect(ff.valid).toEqual([true, true, true, true]);
    const bf = pre.backwardFill(exports, values, valid);
    expect(bf.values).toEqual([1, 4, 4, 4]);
    const li = pre.linearInterpolate(exports, values, valid);
    expect(li.values[1]).toBeCloseTo(2, 12);
    expect(li.values[2]).toBeCloseTo(3, 12);
    // Along order values x (numpy.interp): x = [0, 1, 3, 4] → 1.75, 3.25.
    const lx = pre.linearInterpolate(exports, values, valid, [0, 1, 3, 4]);
    expect(lx.values[1]).toBeCloseTo(1.75, 12);
    expect(lx.values[2]).toBeCloseTo(3.25, 12);
    // Missing order value → that row stays missing.
    const lm = pre.linearInterpolate(exports, values, valid, [0, NaN, 3, 4]);
    expect(lm.valid).toEqual([true, false, true, true]);
  });

  it("round half away from zero", () => {
    const out = pre.roundHalfAway(
      exports,
      [1.25, -1.25, 1.35],
      [true, true, true],
      1,
    );
    expect(out.values).toEqual([1.3, -1.3, 1.4]);
  });
});
