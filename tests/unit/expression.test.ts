import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import {
  parseExpression,
  evaluateExpression,
  evaluateExpressionScalar,
  EXPRESSION_ALLOWLIST,
} from "../../src/preprocessing/expression";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("expression engine (P-15 / P-16 Wasm eval)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("allowlist includes gamma, factorial, erf", () => {
    expect(EXPRESSION_ALLOWLIST.has("gamma")).toBe(true);
    expect(EXPRESSION_ALLOWLIST.has("factorial")).toBe(true);
    expect(EXPRESSION_ALLOWLIST.has("erf")).toBe(true);
  });

  it("rejects unknown functions at parse", () => {
    expect(() => parseExpression("eval([x])")).toThrow(/disallowed/);
    expect(() => parseExpression("sin([x]) + foo([x])")).toThrow(/disallowed/);
  });

  it("element-wise arithmetic and log in Wasm", () => {
    const parsed = parseExpression("log([x]) + 1");
    const out = evaluateExpression(ex, parsed, [
      { values: [Math.E, Math.E ** 2], valid: [true, true] },
    ]);
    expect(out.valid).toEqual([true, true]);
    expect(out.values[0]).toBeCloseTo(2, 12);
    expect(out.values[1]).toBeCloseTo(3, 12);
  });

  it("missing propagates; div by zero is IEEE Inf present", () => {
    const parsed = parseExpression("[a] / [b]");
    const out = evaluateExpression(ex, parsed, [
      { values: [1, 1, 0], valid: [true, false, true] },
      { values: [0, 1, 2], valid: [true, true, true] },
    ]);
    expect(out.valid[0]).toBe(true);
    expect(out.values[0]).toBe(Infinity);
    expect(out.valid[1]).toBe(false);
    expect(out.valid[2]).toBe(true);
    expect(out.values[2]).toBe(0);
  });

  it("trig / hyperbolic / clip / round (half away)", () => {
    const trig = evaluateExpression(ex, parseExpression("sin([x])"), [
      { values: [0, Math.PI / 2], valid: [true, true] },
    ]);
    expect(trig.values[0]).toBeCloseTo(0, 12);
    expect(trig.values[1]).toBeCloseTo(1, 12);

    const clipped = evaluateExpression(
      ex,
      parseExpression("clip([x], -1, 1)"),
      [{ values: [-2, 0.5, 3], valid: [true, true, true] }],
    );
    expect(clipped.values).toEqual([-1, 0.5, 1]);

    const rounded = evaluateExpression(ex, parseExpression("round([x])"), [
      { values: [1.5, -1.5], valid: [true, true] },
    ]);
    expect(rounded.values[0]).toBe(2);
    expect(rounded.values[1]).toBe(-2);
  });

  it("P-16 factorial domain", () => {
    expect(ex.specialFactorial(5)).toBe(120);
    expect(ex.specialFactorial(0)).toBe(1);
    expect(Number.isNaN(ex.specialFactorial(5.5))).toBe(true);
    expect(Number.isNaN(ex.specialFactorial(-1))).toBe(true);
    expect(Number.isFinite(ex.specialFactorial(170))).toBe(true);
    expect(Number.isNaN(ex.specialFactorial(171))).toBe(true);

    const out = evaluateExpression(ex, parseExpression("factorial([n])"), [
      { values: [4, 4.2], valid: [true, true] },
    ]);
    expect(out.values[0]).toBe(24);
    expect(out.valid[1]).toBe(false);
  });

  it("P-16 gamma Lanczos known values", () => {
    // Γ(1)=1, Γ(2)=1, Γ(0.5)=√π
    expect(ex.specialGamma(1)).toBeCloseTo(1, 12);
    expect(ex.specialGamma(2)).toBeCloseTo(1, 12);
    expect(ex.specialGamma(0.5)).toBeCloseTo(Math.sqrt(Math.PI), 10);
    expect(Number.isNaN(ex.specialGamma(0))).toBe(true);
    expect(Number.isNaN(ex.specialGamma(-1))).toBe(true);

    const out = evaluateExpression(ex, parseExpression("gamma([x])"), [
      { values: [1, 0.5, 0], valid: [true, true, true] },
    ]);
    expect(out.values[0]).toBeCloseTo(1, 12);
    expect(out.values[1]).toBeCloseTo(Math.sqrt(Math.PI), 10);
    expect(out.valid[2]).toBe(false);
  });

  it("P-16 erf absolute error ≤ 1e-15 on probe set", () => {
    // Known: erf(0)=0, erf(∞)=1; erf(0.5) ≈ 0.5204998778130465
    expect(ex.specialErf(0)).toBe(0);
    expect(Math.abs(ex.specialErf(0.5) - 0.5204998778130465)).toBeLessThan(
      1e-15,
    );
    expect(Math.abs(ex.specialErf(1) - 0.8427007929497149)).toBeLessThan(1e-15);
    expect(Math.abs(ex.specialErf(-1) + 0.8427007929497149)).toBeLessThan(
      1e-15,
    );
    expect(ex.specialErf(6)).toBeCloseTo(1, 14);
  });

  it("reductions mean/sum and rank", () => {
    const mean = evaluateExpression(ex, parseExpression("mean([x])"), [
      { values: [1, 2, 3, 0], valid: [true, true, true, false] },
    ]);
    expect(mean.values.every((v) => Math.abs(v - 2) < 1e-12)).toBe(true);

    const sum = evaluateExpression(ex, parseExpression("sum([x])"), [
      { values: [1, 2, 3], valid: [true, true, true] },
    ]);
    expect(sum.values[0]).toBe(6);

    const rank = evaluateExpression(ex, parseExpression("rank([x])"), [
      { values: [30, 10, 20, 20], valid: [true, true, true, true] },
    ]);
    // average ranks: 10→1, 20→2.5, 20→2.5, 30→4
    expect(rank.values[1]).toBe(1);
    expect(rank.values[2]).toBe(2.5);
    expect(rank.values[3]).toBe(2.5);
    expect(rank.values[0]).toBe(4);
  });

  it("nested mean(log([x])) and comparisons", () => {
    const nested = evaluateExpression(ex, parseExpression("mean(log([x]))"), [
      { values: [Math.E, Math.E ** 2, Math.E ** 3], valid: [true, true, true] },
    ]);
    expect(nested.values[0]).toBeCloseTo(2, 10);

    const cmp = evaluateExpression(ex, parseExpression("[x] > 2"), [
      { values: [1, 2, 3], valid: [true, true, true] },
    ]);
    expect(cmp.values).toEqual([0, 0, 1]);
  });

  it("constant scalar eval without columns", () => {
    const s = evaluateExpressionScalar(ex, parseExpression("erf(0.5)"));
    expect(s.valid).toBe(true);
    expect(Math.abs(s.value - 0.5204998778130465)).toBeLessThan(1e-15);
  });
});
