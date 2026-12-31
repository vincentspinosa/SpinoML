import { describe, expect, it } from "vitest";
import { getAlgorithm } from "../../src/models/registry";
import "../../src/models/specs";
import { searchableParams } from "../../src/search/experiment-search";
import { validateParams, type ParamSpec, type ParamValues } from "../../src/core/params";

/**
 * The validation rules of src/core/params.ts, one test each. Every
 * parameter of the registry is checked by these rules before any computation, so with this table a test
 * per parameter for a value out of range or of the wrong type is not needed.
 */
describe("validateParams: one test per rule", () => {
  const num = (extra: Partial<ParamSpec> = {}): ParamSpec => ({ name: "v", type: "number", default: 1, ...extra }) as ParamSpec;
  const errs = (spec: ParamSpec, v: unknown) => validateParams([spec], { [spec.name]: v } as ParamValues);

  it("inclusive minimum and maximum: the bounds are accepted, beyond them refused", () => {
    expect(errs(num({ min: 0 }), 0)).toEqual([]);
    expect(errs(num({ min: 0 }), -1e-12)).toEqual(['"v" must be ≥ 0.']);
    expect(errs(num({ max: 1 }), 1)).toEqual([]);
    expect(errs(num({ max: 1 }), 1 + 1e-12)).toEqual(['"v" must be ≤ 1.']);
  });

  it("exclusive minimum and maximum: the bounds are refused", () => {
    expect(errs(num({ min: 0, exclusiveMin: true }), 0)).toEqual(['"v" must be > 0.']);
    expect(errs(num({ min: 0, exclusiveMin: true }), 1e-300)).toEqual([]);
    expect(errs(num({ max: 1, exclusiveMax: true }), 1)).toEqual(['"v" must be < 1.']);
  });

  it("numbers: not a number, not finite, an int given a fraction", () => {
    expect(errs(num(), "1")).toEqual(['"v" must be a number.']);
    expect(errs(num(), Number.NaN)).toEqual(['"v" must be a number.']);
    expect(errs(num(), Number.POSITIVE_INFINITY)).toEqual(['"v" must be a number.']);
    expect(errs(num({ type: "int" }), 2.5)).toEqual(['"v" must be an integer.']);
    expect(errs(num({ type: "int" }), -3)).toEqual([]);
  });

  it("null: refused unless the parameter is nullable", () => {
    expect(errs(num(), null)).toEqual(['"v" cannot be empty.']);
    expect(errs(num({ nullable: true }), null)).toEqual([]);
  });

  it("seeds: a non-negative integer (number, bigint or digits); 0 is a seed", () => {
    const seed = { name: "seed", type: "seed", default: "0" } as ParamSpec;
    for (const ok of [0, 7, 0n, "0", "123456789012345678901"]) expect(errs(seed, ok), String(ok)).toEqual([]);
    for (const bad of [-1, 1.5, "-1", "1e3", "x"]) expect(errs(seed, bad), String(bad)).toEqual(['"seed" must be a non-negative integer seed.']);
  });

  it("enums, bools, texts and lists of columns", () => {
    const e = { name: "m", type: "enum", default: "a", choices: ["a", "b"] } as ParamSpec;
    expect(errs(e, "b")).toEqual([]);
    expect(errs(e, "c")).toEqual(['"m" must be one of a, b.']);
    expect(errs({ name: "b", type: "bool", default: false } as ParamSpec, 0)).toEqual(['"b" must be true or false.']);
    expect(errs({ name: "t", type: "string", default: "" } as ParamSpec, 3)).toEqual(['"t" must be text.']);
    expect(errs({ name: "c", type: "columns", default: [] } as ParamSpec, ["a", 1])).toEqual(['"c" must be a list of columns.']);
  });

  it("lists: the type of each item is checked (an empty list passes this rule: each operation's suite says what it gives)", () => {
    const l = { name: "l", type: "list", default: [1], items: "number" } as ParamSpec;
    expect(errs(l, [1, 2])).toEqual([]);
    expect(errs(l, [1, "2"])).toEqual(['"l" must be a list of numbers.']);
    expect(errs(l, [1, Number.NaN])).toEqual(['"l" must be a list of numbers.']);
    expect(errs({ name: "s", type: "list", default: ["a"] } as ParamSpec, ["a", 1])).toEqual(['"s" must be a list of strings.']);
  });

  it("unknown names, and a parameter whose dependsOn condition is false is not checked", () => {
    expect(validateParams([num()], { w: 1 } as ParamValues)).toEqual(['Unknown parameter "w".']);
    const specs = [{ name: "mode", type: "enum", default: "a", choices: ["a", "b"] }, { name: "q", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "mode", values: ["b"] } }] as ParamSpec[];
    expect(validateParams(specs, { q: 5 } as ParamValues)).toEqual([]);
    expect(validateParams(specs, { mode: "b", q: 5 } as ParamValues)).toEqual(['"q" must be ≤ 1.']);
  });
});

describe("hyperparameter search", () => {
  it("never searches parameters that only change the report", () => {
    const names = searchableParams(getAlgorithm("linear_regression")).map((p) => p.name);
    expect(names).not.toContain("inference");
    expect(names).not.toContain("confidenceLevel");
  });
});
