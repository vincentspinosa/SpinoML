/**
 * Names and options (SDK Implementation, Step 4 B and D T2): the generated maps cover every
 * algorithm and operation parameter and are one-to-one; option validation refuses unknown keys,
 * checks types, ranges and choices with the engine's checks, keeps falsy values and refuses a
 * parameter whose `dependsOn` condition is false. Model classes check their parameters the same way.
 */
import { describe, expect, it } from "vitest";
import "../../../src/models/specs";
import "../../../src/pipeline/ops";
import { getAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../../src/models/registry";
import { listOperations } from "../../../src/pipeline/registry";
import { ALGORITHM_PARAMS, MODEL_CLASS_NAMES, OPERATION_FUNCTIONS, OPERATION_PARAMS, PREPROCESSING_CATEGORIES } from "../src/internal/names.generated";
import { algorithmNames, camelOf, snakeOf } from "../src/internal/names";
import { closest, validateOptions } from "../src/internal/options";
import { OptionError } from "../src/internal/errors";
import { Model, engineParamsOf } from "../src/models/model";
import * as classes from "../src/models/classes.generated";
import * as preprocessing from "../src/preprocessing/index";
import { CATEGORIES } from "../../../src/app-core/categories";

const oneToOne = (m: Readonly<Record<string, string>>) => new Set(Object.keys(m)).size === new Set(Object.values(m)).size;

describe("generated names", () => {
  it("every algorithm parameter, one-to-one, snake ↔ camel", () => {
    const algs = listAlgorithms({ includeBaselines: true });
    expect(Object.keys(ALGORITHM_PARAMS).sort()).toEqual(algs.map((a) => a.id).sort());
    let n = 0;
    for (const a of algs) {
      const m = ALGORITHM_PARAMS[a.id]!;
      expect(Object.values(m).sort(), a.id).toEqual(a.params.map((p) => p.name).sort());
      expect(oneToOne(m), a.id).toBe(true);
      for (const [s, c] of Object.entries(m)) {
        expect(snakeOf(c)).toBe(s);
        // camelOf inverts every name but a leading capital (svc's C → c), which only the map knows.
        if (!/^[A-Z]/.test(c)) expect(camelOf(s)).toBe(c);
        expect(s).toMatch(/^[a-z][a-z0-9_]*$/);
      }
      n += a.params.length;
    }
    expect(n).toBe(275);
  });

  it("every operation parameter, one-to-one; one function per operation", () => {
    const ops = listOperations();
    expect(ops.length).toBe(108);
    expect(Object.keys(OPERATION_FUNCTIONS).sort()).toEqual(ops.map((o) => o.id).sort());
    expect(new Set(Object.values(OPERATION_FUNCTIONS)).size).toBe(108);
    for (const o of ops) {
      expect(Object.values(OPERATION_PARAMS[o.id]!).sort(), o.id).toEqual(o.params.map((p) => p.name).sort());
      expect(oneToOne(OPERATION_PARAMS[o.id]!), o.id).toBe(true);
      expect(OPERATION_FUNCTIONS[o.id]).toBe(camelOf(o.id));
    }
  });

  it("26 model classes, one per algorithm", () => {
    expect(Object.keys(MODEL_CLASS_NAMES).sort()).toEqual(listAlgorithms({ includeBaselines: true }).map((a) => a.id).sort());
    expect(Object.keys(classes.MODEL_CLASSES).length).toBe(26);
    for (const [id, name] of Object.entries(MODEL_CLASS_NAMES)) expect((classes as Record<string, unknown>)[name], name).toBe(classes.MODEL_CLASSES[id]);
  });

  it("spinoml/preprocessing: the 108 functions and the 17 namespaces, by category", () => {
    const fns = Object.entries(preprocessing).filter(([, v]) => typeof v === "function").map(([k]) => k);
    expect(fns.sort()).toEqual(Object.values(OPERATION_FUNCTIONS).sort());
    expect(PREPROCESSING_CATEGORIES.map((c) => c.id)).toEqual(CATEGORIES.map((c) => c.id));
    for (const c of PREPROCESSING_CATEGORIES) {
      const ns = (preprocessing as unknown as Record<string, Record<string, unknown>>)[c.namespace]!;
      expect(Object.keys(ns).filter((k) => typeof ns[k] === "function").sort(), c.id).toEqual(c.ops.map((id) => OPERATION_FUNCTIONS[id]).sort());
      expect(c.subpath).toBe(c.ops.length >= 2);
    }
    expect(PREPROCESSING_CATEGORIES.filter((c) => c.subpath).length).toBe(14);
  });
});

describe("validateOptions", () => {
  const ridge = getAlgorithm("ridge");
  const names = algorithmNames("ridge");

  it("returns engine names; omitted (undefined) keys stay omitted", () => {
    expect(validateOptions(ridge.params, { alpha: 2, fit_intercept: undefined }, "Ridge", names)).toEqual({ alpha: 2 });
    expect(validateOptions(ridge.params, undefined, "Ridge", names)).toEqual({});
  });

  it("refuses unknown keys, with the closest names", () => {
    expect(() => validateOptions(ridge.params, { alpah: 2 }, "Ridge", names)).toThrow(/unknown option "alpah" \(did you mean "alpha"/);
    expect(() => validateOptions(ridge.params, { fitIntercept: true }, "Ridge", names)).toThrow(/did you mean "fit_intercept"/);
    expect(closest("lerning_rate", ["learning_rate", "epochs"])).toEqual(["learning_rate"]);
  });

  it("checks types, ranges and choices with the engine's wording, under SDK names", () => {
    expect(() => validateOptions(ridge.params, { alpha: -1 }, "Ridge", names)).toThrow('Ridge: "alpha" must be ≥ 0.');
    expect(() => validateOptions(ridge.params, { alpha: "1" }, "Ridge", names)).toThrow('"alpha" must be a number.');
    expect(() => validateOptions(ridge.params, { fit_intercept: 1 }, "Ridge", names)).toThrow('"fit_intercept" must be true or false.');
    expect(() => validateOptions(ridge.params, [], "Ridge", names)).toThrow(OptionError);
    const mlp = getAlgorithm("mlp");
    expect(() => validateOptions(mlp.params, { optimizer: "adamw2" }, "MLP", algorithmNames("mlp"))).toThrow(/"optimizer" must be one of/);
  });

  it("keeps false, 0 and \"\" as values", () => {
    expect(validateOptions(ridge.params, { fit_intercept: false }, "Ridge", names)).toEqual({ fitIntercept: false });
    expect(validateOptions(ridge.params, { alpha: 0 }, "Ridge", names)).toEqual({ alpha: 0 });
    const specs = [{ name: "label", type: "string" as const, default: "x" }];
    expect(validateOptions(specs, { label: "" }, "T")).toEqual({ label: "" });
  });

  it("refuses a parameter whose dependsOn condition is false", () => {
    const withDep = ridge.params.filter((p) => p.dependsOn);
    expect(withDep.length).toBeGreaterThan(0);
    const p = withDep[0]!;
    const other = ridge.params.find((q) => q.name === p.dependsOn!.name)!;
    const off = (other.choices ?? []).find((c) => !p.dependsOn!.values.includes(c));
    const value = p.default ?? (p.type === "list" ? [1] : 1);
    expect(() => validateOptions(ridge.params, { [snakeOf(p.dependsOn!.name)]: off, [snakeOf(p.name)]: value }, "Ridge", names)).toThrow(new RegExp(`"${snakeOf(p.name)}" applies only when "${snakeOf(p.dependsOn!.name)}"`));
    expect(validateOptions(ridge.params, { [snakeOf(p.dependsOn!.name)]: p.dependsOn!.values[0], [snakeOf(p.name)]: value }, "Ridge", names)).toBeTruthy();
  });
});

describe("Model", () => {
  it("every class with no parameters has the registry's defaults", () => {
    for (const [id, Cls] of Object.entries(classes.MODEL_CLASSES)) {
      const m = new Cls();
      expect(m.algorithm_id).toBe(id);
      expect(engineParamsOf(m), id).toEqual(resolveAlgorithmParams(getAlgorithm(id), {}));
      expect(Object.keys(m.params).sort(), id).toEqual(Object.keys(ALGORITHM_PARAMS[id]!).sort());
    }
  });

  it("checks its parameters and names unknown algorithms", () => {
    expect(new classes.MLP({ epochs: 3, learning_rate: 0.01 }).params.epochs).toBe(3);
    expect(() => new classes.MLP({ epoch: 3 } as never)).toThrow(/did you mean "epochs"/);
    expect(() => new Model("ridg")).toThrow(/Unknown algorithm "ridg" \(did you mean "ridge"/);
    expect(Model.list().length).toBe(24);
    expect(Model.list({ include_baselines: true }).length).toBe(26);
  });
});

// Step 0 (Tests Completeness Scan), S3 and S1: the error model. SpinoMLError is the parent of every error the
// package throws, with a code, the original error as `cause` when one is wrapped, and the closest names as
// `suggestions` where a name was not found.
describe("errors (S3)", () => {
  it("every exported error class extends SpinoMLError and has a stable code", async () => {
    const errors = await import("../src/internal/errors");
    const root = await import("../src/index");
    const classesOf = Object.entries(errors).filter(([, v]) => typeof v === "function" && /Error$/.test(String((v as { name?: string }).name)));
    expect(classesOf.length).toBeGreaterThan(20);
    for (const [name, C] of classesOf) {
      expect((root as Record<string, unknown>)[name], `${name} is exported by "spinoml"`).toBe(C);
      if (name === "SpinoMLError") continue;
      expect((C as { prototype: unknown }).prototype instanceof errors.SpinoMLError, name).toBe(true);
    }
    const e = new errors.ColumnNotFoundError('Column "x11" not found.', { column: "x11", suggestions: ["x1"] });
    expect(e).toBeInstanceOf(errors.SpinoMLError);
    expect(e.code).toBe("COLUMN_NOT_FOUND");
    expect(e.name).toBe("ColumnNotFoundError");
    expect(e.details.suggestions).toEqual(["x1"]);
  });

  it("cause: a file error wraps the operating system's error", async () => {
    const { Dataset } = await import("../src/data/index");
    const { FileError, SpinoMLError } = await import("../src/internal/errors");
    const err = await Dataset.load("/no/such/folder/data.csv").then(() => null, (x: unknown) => x);
    expect(err).toBeInstanceOf(FileError);
    expect(err).toBeInstanceOf(SpinoMLError);
    expect((err as InstanceType<typeof FileError>).details.errno).toBe("ENOENT");
    expect((err as Error).cause, "the original error is kept").toBeTruthy();
  });

  it("suggestions: an unknown column names the closest ones", async () => {
    const { Dataset } = await import("../src/data/index");
    const { ColumnNotFoundError } = await import("../src/internal/errors");
    const d = await Dataset.fromText("x1,x2,y\n1,2,3\n4,5,6\n", { name: "s.csv" });
    let err: unknown = null;
    try {
      d.setTarget("x11");
    } catch (x) {
      err = x;
    }
    expect(err).toBeInstanceOf(ColumnNotFoundError);
    expect((err as InstanceType<typeof ColumnNotFoundError>).details.suggestions).toContain("x1");
  });
});
