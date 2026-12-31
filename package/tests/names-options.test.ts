/**
 * Names and options: one class per algorithm, one function per operation; option validation refuses
 * unknown keys (a snake_case name gives the right one), checks types, ranges and choices with the
 * engine's checks, keeps falsy values and refuses a parameter whose `dependsOn` condition is false. Model classes check their parameters the same way.
 */
import { describe, expect, it } from "vitest";
import "../../src/models/specs";
import "../../src/pipeline/ops";
import { getAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../src/models/registry";
import { getOperation, listOperations } from "../../src/pipeline/registry";
import { MODEL_CLASS_NAMES, OPERATION_FUNCTIONS, PREPROCESSING_CATEGORIES } from "../src/internal/names.generated";
import { closest, validateOptions } from "../src/internal/options";
import { OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { Chart } from "../src/charts/chart";
import { Dataset } from "../src/data/dataset";
import { DataScript } from "../src/data/script";
import { printDataset } from "../src/data/print";
import { describeOperation, listOperations as operationList } from "../src/data/operations";
import { describeModel, listMetrics } from "../src/models/describe";
import { listMetrics as registeredMetrics } from "../../src/metrics/registry";
import { Model } from "../src/models/model";
import * as classes from "../src/models/classes.generated";
import * as preprocessing from "../src/preprocessing/index";
import { CATEGORIES } from "../../src/workflow/categories";

const camelOf = (id: string) => id.replace(/_([a-z0-9])/g, (_m, c: string) => c.toUpperCase());

describe("generated names", () => {
  it("one function per operation", () => {
    const ops = listOperations();
    expect(ops.length).toBe(54);
    expect(Object.keys(OPERATION_FUNCTIONS).sort()).toEqual(ops.map((o) => o.id).sort());
    expect(new Set(Object.values(OPERATION_FUNCTIONS)).size).toBe(54);
    for (const o of ops) expect(OPERATION_FUNCTIONS[o.id]).toBe(camelOf(o.id));
  });

  it("14 model classes, one per algorithm", () => {
    expect(Object.keys(MODEL_CLASS_NAMES).sort()).toEqual(listAlgorithms({ includeBaselines: true }).map((a) => a.id).sort());
    expect(Object.keys(classes.MODEL_CLASSES).length).toBe(14);
    for (const [id, name] of Object.entries(MODEL_CLASS_NAMES)) expect((classes as Record<string, unknown>)[name], name).toBe(classes.MODEL_CLASSES[id]);
  });

  it("spinoml/preprocessing: the 54 functions and the 16 namespaces, by category", () => {
    const fns = Object.entries(preprocessing).filter(([, v]) => typeof v === "function").map(([k]) => k);
    expect(fns.sort()).toEqual(Object.values(OPERATION_FUNCTIONS).sort());
    expect(PREPROCESSING_CATEGORIES.map((c) => c.id)).toEqual(CATEGORIES.map((c) => c.id));
    for (const c of PREPROCESSING_CATEGORIES) {
      const ns = (preprocessing as unknown as Record<string, Record<string, unknown>>)[c.namespace]!;
      expect(Object.keys(ns).filter((k) => typeof ns[k] === "function").sort(), c.id).toEqual(c.ops.map((id) => OPERATION_FUNCTIONS[id]).sort());
      expect(c.subpath).toBe(c.ops.length >= 2);
    }
    expect(PREPROCESSING_CATEGORIES.filter((c) => c.subpath).length).toBe(11);
  });
});

describe("descriptions for an application's forms", () => {
  it("every model: its settings under the package's names, with the values the model uses; plain JSON", () => {
    for (const a of listAlgorithms({ includeBaselines: true })) {
      const d = describeModel(a.id);
      expect(d.parameters.map((p) => p.name), a.id).toEqual(a.params.map((p) => p.name));
      expect(JSON.parse(JSON.stringify(d)), a.id).toEqual(d);
      const names = new Set(d.parameters.map((p) => p.name));
      for (const p of d.parameters) {
        if (p.dependsOn) expect(names.has(p.dependsOn.name), `${a.id}.${p.name}`).toBe(true);
        if (p.type === "enum") expect(p.choices, `${a.id}.${p.name}`).toContain(p.default);
      }
      // The defaults described are those of a model made without options.
      const params = new Model(a.id).params;
      for (const p of d.parameters) if (p.name in params && typeof params[p.name] !== "bigint") expect(p.default, `${a.id}.${p.name}`).toEqual(params[p.name]);
    }
    expect(() => describeModel("random_forest")).toThrow(/did you mean/);
  });

  it("every operation, by category, and every metric; plain JSON", () => {
    expect(operationList().length).toBe(54);
    expect(new Set(operationList().map((o) => o.opId))).toEqual(new Set(listOperations().map((o) => o.id)));
    expect(operationList("scaling").map((o) => o.opId)).toEqual(CATEGORIES.find((c) => c.id === "scaling")!.ops);
    for (const { opId, categoryLabel } of operationList()) {
      const d = describeOperation(opId);
      expect(JSON.parse(JSON.stringify(d)), opId).toEqual(d);
      expect(categoryLabel.startsWith("sb."), opId).toBe(false);
      expect(d.parameters.map((p) => p.name), opId).toEqual(getOperation(opId).params.map((p) => p.name));
    }
    expect(() => operationList("scalling")).toThrow(/did you mean "scaling"/);
    expect(() => describeOperation("scale_min_max")).toThrow(/did you mean/);
    expect(listMetrics().map((m) => m.metricId)).toEqual(registeredMetrics().map((m) => m.id));
    expect(listMetrics("regression").every((m) => m.tasks.includes("regression"))).toBe(true);
    expect(listMetrics("regression").find((m) => m.metricId === "r2")).toMatchObject({ direction: "higher" });
    expect(() => listMetrics("ranking" as never)).toThrow(OptionError);
  });
});

describe("validateOptions", () => {
  const ridge = getAlgorithm("ridge");

  it("omitted (undefined) keys stay omitted", () => {
    expect(validateOptions(ridge.params, { alpha: 2, fitIntercept: undefined }, "Ridge")).toEqual({ alpha: 2 });
    expect(validateOptions(ridge.params, undefined, "Ridge")).toEqual({});
  });

  it("refuses unknown keys, with the closest names", () => {
    expect(() => validateOptions(ridge.params, { alpah: 2 }, "Ridge")).toThrow(/unknown option "alpah" \(did you mean "alpha"/);
    expect(() => validateOptions(ridge.params, { fit_intercept: true }, "Ridge")).toThrow('unknown option "fit_intercept": use "fitIntercept"');
    expect(closest("lerningRate", ["learningRate", "epochs"])).toEqual(["learningRate"]);
  });

  it("checks types, ranges and choices with the engine's wording", () => {
    expect(() => validateOptions(ridge.params, { alpha: -1 }, "Ridge")).toThrow('Ridge: "alpha" must be ≥ 0.');
    expect(() => validateOptions(ridge.params, { alpha: "1" }, "Ridge")).toThrow('"alpha" must be a number.');
    expect(() => validateOptions(ridge.params, { fitIntercept: 1 }, "Ridge")).toThrow('"fitIntercept" must be true or false.');
    expect(() => validateOptions(ridge.params, [], "Ridge")).toThrow(OptionError);
    const mlp = getAlgorithm("mlp");
    expect(() => validateOptions(mlp.params, { optimizer: "adamw2" }, "MLP")).toThrow(/"optimizer" must be one of/);
  });

  it("keeps false, 0 and \"\" as values", () => {
    expect(validateOptions(ridge.params, { fitIntercept: false }, "Ridge")).toEqual({ fitIntercept: false });
    expect(validateOptions(ridge.params, { alpha: 0 }, "Ridge")).toEqual({ alpha: 0 });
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
    expect(() => validateOptions(ridge.params, { [p.dependsOn!.name]: off, [p.name]: value }, "Ridge")).toThrow(new RegExp(`"${p.name}" applies only when "${p.dependsOn!.name}"`));
    expect(validateOptions(ridge.params, { [p.dependsOn!.name]: p.dependsOn!.values[0], [p.name]: value }, "Ridge")).toBeTruthy();
  });
});

describe("Model", () => {
  it("every class with no parameters has the registry's defaults", () => {
    for (const [id, Cls] of Object.entries(classes.MODEL_CLASSES)) {
      const m = new Cls();
      expect(m.algorithmId).toBe(id);
      expect(m.params, id).toEqual(resolveAlgorithmParams(getAlgorithm(id), {}));
      expect(Object.keys(m.params).sort(), id).toEqual(Object.keys(Object.fromEntries(getAlgorithm(id).params.map((p) => [p.name, 0]))).sort());
    }
  });

  it("checks its parameters and names unknown algorithms", () => {
    expect(new classes.MLP({ epochs: 3, learningRate: 0.01 }).params.epochs).toBe(3);
    expect(() => new classes.MLP({ epoch: 3 } as never)).toThrow(/did you mean "epochs"/);
    expect(() => new Model("ridg")).toThrow(/Unknown algorithm "ridg" \(did you mean "ridge"/);
    expect(Model.list().length).toBe(12);
    expect(Model.list({ includeBaselines: true }).length).toBe(14);
  });
});

// The error model. SpinoMLError is the parent of every error the
// package throws, with a code, the original error as `cause` when one is wrapped, and the closest names as
// `suggestions` where a name was not found.
describe("errors", () => {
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

describe("snake_case names", () => {
  it("every option, in every place that takes options, gives the right name", async () => {
    const d = await Dataset.fromText("a,b,y\n1.5,2,0.1\n2.5,1,1.7\n3.5,4,0.4\n4.5,3,2.2\n5.5,5,0.9\n6.5,1,1.3\n");
    const train = (o: object) => new Model("ridge").train("y", d, o as never);
    const cases: Array<[() => unknown, string, string]> = [
      [() => new Model("logistic_regression", { c: 1 }), "c", "C"],
      [() => new Model("random_forest_classifier", { n_estimators: 10 }), "n_estimators", "nEstimators"],
      [() => train({ validation_data: d }), "validation_data", "validationData"],
      [() => train({ permutation_importance: {} }), "permutation_importance", "permutationImportance"],
      [() => train({ protocol: { kind: "kfold", n_folds: 3 } }), "n_folds", "nFolds"],
      [() => new Model("ridge").search("y", d, { spaces: { alpha_selection: ["manual"] } }), "alpha_selection", "alphaSelection"],
      [() => Dataset.fromText("a\n1\n", { missing_tokens: [] } as never), "missing_tokens", "missingTokens"],
      [() => new DataScript().add("one_hot", { columns: ["a"], fit_on: "all" }), "fit_on", "fitOn"],
      [() => new DataScript().add("impute_simple", { columns: ["a"], keep_output: true }), "keep_output", "keepOutput"],
      [() => preprocessing.scaleStandard(d, { columns: ["a"], with_mean: true } as never), "with_mean", "withMean"],
      [() => d.toCsv("x.csv", { line_ending: "lf" } as never), "line_ending", "lineEnding"],
      [() => printDataset(d, { max_col_width: 9 } as never), "max_col_width", "maxColWidth"],
      [() => Chart.create("scatter_trend", { dataset: d }, { columns: ["a", "b"], group_by: "y" } as never), "group_by", "groupBy"],
      [() => Chart.create("roc", { outputs_file: "x" } as never), "outputs_file", "outputsFile"],
      [() => SpinoML.configure({ max_jobs_per_worker: 2 } as never), "max_jobs_per_worker", "maxJobsPerWorker"],
    ];
    for (const [f, given, right] of cases) {
      const err = await Promise.resolve().then(f).then(() => null, (e: unknown) => e as Error);
      expect(err?.message, given).toContain(`"${given}": use "${right}"`);
    }
  });
});
