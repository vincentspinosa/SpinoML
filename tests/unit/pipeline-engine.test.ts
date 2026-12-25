/** Phase 5 engine guarantees: leakage, roles, validation, fitted re-application, checks, code export. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import {
  ALL_OPERATIONS,
  PipelineRunError,
  applyFitted,
  generatePandasScript,
  makeStep,
  newScript,
  parseFitted,
  parseScript,
  runPipeline,
  schemaOf,
  selectByType,
  selectionChanges,
  serializeFitted,
  serializeScript,
  validatePipeline,
  convertLegacyPipeline,
  bindColumnNames,
} from "../../src/pipeline";
import { buildPipeline } from "../../src/project/pipeline";
import type { RoleMap } from "../../src/workspace/roles";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

const f = (id: string, v: (number | null)[]): ColumnData => ({
  meta: { id, name: id, storedType: "Float", identifierLike: false },
  values: v.map((x) => x ?? 0),
  valid: v.map((x) => x !== null),
});
const s = (id: string, v: string[]): ColumnData => ({
  meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] },
  values: v,
  valid: v.map(() => true),
});

const N = 40;
const X1 = Array.from({ length: N }, (_, i) => (i % 9 === 4 ? null : Math.sin(i) * 10 + i * 0.3));
const X2 = Array.from({ length: N }, (_, i) => Math.cos(i * 1.3) * 3 + 5);
const COLOR = Array.from({ length: N }, (_, i) => ["a", "b", "c"][i % 3]!);
const Y = X2.map((v, i) => v * 2 + (i % 5));
const ID = Array.from({ length: N }, (_, i) => 1000 + i);

let ds: CanonicalDataset;
const roles: RoleMap = { x1: "feature", x2: "feature", color: "feature", y: "target", id: "id" };

describe("pipeline engine", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
    ds = await createDataset({ id: "d", rowCount: N, columns: [f("id", ID), f("x1", X1), f("x2", X2), s("color", COLOR), f("y", Y)] });
  });

  it("every operation is registered once with a doc, valid params and a version", () => {
    const ids = ALL_OPERATIONS.map((o) => o.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids.length).toBeGreaterThanOrEqual(45);
    for (const o of ALL_OPERATIONS) {
      expect(o.doc.summary.length).toBeGreaterThan(10);
      expect(o.version).toBeGreaterThanOrEqual(1);
      expect(typeof o.schemaEffect).toBe("function");
      if (o.kind === "fitted") expect(typeof o.fit).toBe("function");
      if (o.kind === "split") expect(typeof o.split).toBe("function");
    }
    // Consolidations (P-D5 / P-D6 / P-D7): old single-purpose entries are not registered.
    for (const gone of ["text_equals", "text_prefix", "poly_single", "drop_empty_rows", "label_target"]) expect(ids).not.toContain(gone);
  });

  it("rules never select target / id columns; fitted steps learn on training rows only", async () => {
    const script = newScript("p");
    script.steps.push(makeStep("split_train_test", [], { test: 0.25, seed: 3 }));
    script.steps.push(makeStep("impute_simple", selectByType("numeric"), { strategy: "mean" }));
    script.steps.push(makeStep("scale_standard", selectByType("numeric")));
    const res = await runPipeline(ex, ds, roles, script);
    const imp = res.record.steps[1]!;
    expect(imp.resolvedColumns.map((c) => c.name)).toEqual(["x1", "x2"]);
    expect(imp.protectedByRole.sort()).toEqual(["id", "y"]);
    expect(res.output.columns.find((c) => c.meta.name === "y")!.values).toEqual(Y); // target untouched
    // The imputation mean is the mean of TRAINING x1 values only.
    const train = new Set(res.partitions!.rowIds.train);
    const trainX1 = X1.filter((v, i) => v !== null && train.has(ds.rowIds[i]!)) as number[];
    const allX1 = X1.filter((v) => v !== null) as number[];
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    const fill = (imp.diagnostics.fill as Record<string, number>).x1!;
    expect(fill).toBeCloseTo(mean(trainX1), 12);
    expect(Math.abs(fill - mean(allX1))).toBeGreaterThan(1e-6);
    expect(imp.fitRowCount).toBe(res.partitions!.rowIds.train!.length);
    expect(res.record.explorationFit).toBe(false);
  });

  it("refuses fitOn=all after a split; flags exploration fits without a split", async () => {
    const bad = newScript("bad");
    bad.steps.push(makeStep("split_train_test", [], { test: 0.25 }));
    bad.steps.push(makeStep("scale_standard", ["x2"], {}, { fitOn: "all" }));
    await expect(runPipeline(ex, ds, roles, bad)).rejects.toThrow(PipelineRunError);
    await expect(runPipeline(ex, ds, roles, bad)).rejects.toThrow(/leak/);
    const v = validatePipeline(bad, schemaOf(ds), roles);
    expect(v.ok).toBe(false);
    expect(v.steps[1]!.errors.join(" ")).toMatch(/leak/);

    const explore = newScript("e");
    explore.steps.push(makeStep("scale_standard", ["x2"]));
    const r = await runPipeline(ex, ds, roles, explore);
    expect(r.record.explorationFit).toBe(true);
    expect(r.fitted.explorationFit).toBe(true);
  });

  it("validation without data: missing column, target dropped, second split, wrong type", () => {
    const p = newScript("v");
    p.steps.push(makeStep("split_train_test"));
    p.steps.push(makeStep("drop_columns", ["x2"]));
    p.steps.push(makeStep("scale_standard", ["x2"])); // x2 gone
    p.steps.push(makeStep("drop_columns", { mode: "include", explicit: ["y"], rules: [] })); // target
    p.steps.push(makeStep("split_group"));
    p.steps.push(makeStep("scale_standard", ["color"])); // text column
    const v = validatePipeline(p, schemaOf(ds), roles);
    expect(v.steps[2]!.errors.join(" ")).toMatch(/not available/);
    expect(v.steps[3]!.errors.join(" ")).toMatch(/target/);
    expect(v.steps[4]!.errors.join(" ")).toMatch(/one split/);
    expect(v.steps[5]!.errors.join(" ")).toMatch(/Categorical/);
  });

  it("fitted pipeline: re-applied to new data by column NAME, no re-fit, training-only steps skipped", async () => {
    const script = newScript("f");
    script.steps.push(makeStep("split_train_test", [], { test: 0.25, seed: 1 }));
    script.steps.push(makeStep("drop_duplicates", ["x2"])); // training-only
    script.steps.push(makeStep("impute_simple", ["x1"], { strategy: "median", addIndicator: true }));
    script.steps.push(makeStep("one_hot", ["color"], { handleUnknown: "ignore" }));
    script.steps.push(makeStep("scale_minmax", ["x1", "x2"]));
    const res = await runPipeline(ex, ds, roles, script);
    const fitted = parseFitted(serializeFitted(res.fitted));
    // New data: other column ids and order, no target, an unseen color, 3 rows.
    const fresh = await createDataset({
      id: "new",
      rowCount: 3,
      columns: [
        { ...s("cc", ["b", "zzz", "a"]), meta: { id: "k1", name: "color", storedType: "Categorical", identifierLike: false, categories: ["b", "zzz", "a"] } },
        { ...f("k2", [X2[0]!, X2[1]!, X2[2]!]), meta: { id: "k2", name: "x2", storedType: "Float", identifierLike: false } },
        { ...f("k3", [X1[0]!, null, X1[2]!]), meta: { id: "k3", name: "x1", storedType: "Float", identifierLike: false } },
        { ...f("k4", [1, 2, 3]), meta: { id: "k4", name: "id", storedType: "Float", identifierLike: false } },
      ],
    });
    const out = await applyFitted(ex, fitted, fresh);
    expect(out.skipped).toHaveLength(1);
    const get = (d: CanonicalDataset, n: string) => d.columns.find((c) => c.meta.name === n)!;
    // Row 0 of new data = row 0 of the training data → same transformed values.
    expect((get(out.dataset, "x2").values as number[])[0]).toBeCloseTo((get(res.output, "x2").values as number[])[0]!, 12);
    expect((get(out.dataset, "x1").values as number[])[0]).toBeCloseTo((get(res.output, "x1").values as number[])[0]!, 12);
    expect((get(out.dataset, "x1_missing").values as number[])[1]).toBe(1);
    expect(out.dataset.columns.filter((c) => c.meta.name.startsWith("color_")).map((c) => (c.values as number[])[1])).toEqual([0, 0, 0]);
    expect(out.warnings.join(" ")).toMatch(/unseen/);
    // Missing feature column → refused.
    const broken = await createDataset({ id: "b", rowCount: 1, columns: [{ ...f("k", [1]), meta: { id: "k", name: "x2", storedType: "Float", identifierLike: false } }] });
    await expect(applyFitted(ex, fitted, broken)).rejects.toThrow(/missing/);
  });

  it("checks: contamination (duplicate rows, shared groups) and target leakage (lineage, |r|)", async () => {
    const dup = await createDataset({
      id: "dd",
      rowCount: N,
      columns: [f("x2", X2.map((v, i) => (i < 20 ? v : X2[i - 20]!))), s("g", COLOR.map((v, i) => (i < 20 ? v : COLOR[i - 20]!))), f("y", Y.map((v, i) => (i < 20 ? v : Y[i - 20]!)))],
    });
    const p = newScript("c");
    p.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 2 }));
    const r = await runPipeline(ex, dup, { x2: "feature", g: "group", y: "target" }, p);
    const ids = r.record.checks.map((c) => c.id);
    expect(ids).toContain("contamination_rows");
    expect(ids).toContain("contamination_groups");

    const leak = newScript("l");
    leak.steps.push(makeStep("expression", [], { formula: "[y] * 2 + [x2]", name: "leaky" }));
    leak.steps.push(makeStep("expression", [], { formula: "[x2] * 3", name: "copy" }));
    const l = await runPipeline(ex, ds, { ...roles, x2: "feature" }, leak);
    const lineage = l.record.checks.find((c) => c.id === "leak_lineage");
    expect(lineage?.message).toMatch(/leaky/);
    expect(l.record.checks.some((c) => c.id === "leak_lineage" && c.message.includes("copy"))).toBe(false);
  });

  it("selection changes between runs are reported (⇄ UI safeguard)", async () => {
    const p = newScript("s");
    p.steps.push(makeStep("scale_standard", selectByType("numeric")));
    const a = await runPipeline(ex, ds, roles, p);
    const b = await runPipeline(ex, ds, { ...roles, x2: "exclude" }, p);
    expect(selectionChanges(a.record, b.record)).toEqual([{ stepId: p.steps[0]!.id, added: [], removed: ["x2"] }]);
  });

  it("generated pandas code runs and reproduces the scaled values", async () => {
    const p = newScript("code");
    p.steps.push(makeStep("split_train_test", [], { test: 0.25, seed: 4 }));
    p.steps.push(makeStep("impute_simple", ["x1"], { strategy: "median" }));
    p.steps.push(makeStep("scale_standard", ["x1", "x2"]));
    p.steps.push(makeStep("one_hot", ["color"]));
    const res = await runPipeline(ex, ds, roles, p);
    let code = generatePandasScript(res.record, "data.csv");
    // Use SpinoML's partition so the comparison is exact (numpy's shuffle differs).
    const trainIdx = ds.rowIds.map((id, i) => (res.partitions!.rowIds.train!.includes(id) ? i : -1)).filter((i) => i >= 0);
    code = code.replace(/is_train = df\.index\.isin\(_tr\)/, `is_train = df.index.isin(${JSON.stringify(trainIdx)})`);
    const csv = ["id,x1,x2,color,y", ...ID.map((_, i) => `${ID[i]},${X1[i] ?? ""},${X2[i]},${COLOR[i]},${Y[i]}`)].join("\n");
    const tmp = fs.mkdtempSync(path.join(fs.realpathSync("/tmp"), "spino-"));
    fs.writeFileSync(path.join(tmp, "data.csv"), csv);
    const py = spawnSync("python3", ["-c", `${code}\nimport json\nprint(json.dumps({"x1": df["x1"].tolist(), "x2": df["x2"].tolist(), "cols": list(df.columns)}))`], { cwd: tmp, encoding: "utf8" });
    expect(py.stderr).toBe("");
    const out = JSON.parse(py.stdout) as { x1: number[]; x2: number[]; cols: string[] };
    const ours = (n: string) => res.output.columns.find((c) => c.meta.name === n)!.values as number[];
    out.x1.forEach((v, i) => expect(v).toBeCloseTo(ours("x1")[i]!, 10));
    out.x2.forEach((v, i) => expect(v).toBeCloseTo(ours("x2")[i]!, 10));
    expect(out.cols).toEqual(expect.arrayContaining(["color_a", "color_b", "color_c"]));
  });

  it("scripts serialize; legacy 1.0.0 pipelines convert onto registry operations", () => {
    const p = newScript("ser");
    p.steps.push(makeStep("scale_robust", ["x2"], { quantileLow: 5 }));
    expect(parseScript(serializeScript(p))).toEqual(p);
    const legacy = buildPipeline([{ id: "impute_median", params: { column: "x1" } }, { id: "text_contains", params: { column: "color", value: "a" } }]);
    const { script } = convertLegacyPipeline(legacy);
    expect(script.steps.map((s) => [s.opId, s.params])).toEqual([
      ["impute_simple", { strategy: "median" }],
      ["text_match", { mode: "contains", value: "a" }],
    ]);
    const bound = bindColumnNames(script, ds.columns.map((c) => ({ id: c.meta.id, name: c.meta.name })));
    expect(bound.steps[0]!.columns.explicit).toEqual(["x1"]);
  });
});

/**
 * Step 0 (Tests Completeness Scan), generic proposals:
 * G3 — a filter can keep no row, so every operation can receive a dataset with 0 rows: each one returns
 *      0 rows, or refuses with a step error; none crashes outside the step or hangs.
 * G8 — every parameter reaches the computation: for each operation that runs with its defaults on this
 *      dataset, each active parameter changed to another valid value changes the output. A parameter that
 *      has no effect here must be listed below with the reason, so a dropped parameter is never silent.
 */
describe("every operation: no rows (G3), and every parameter reaches the computation (G8)", () => {
  let ex: EngineExports;
  let data: CanonicalDataset;
  let empty: CanonicalDataset;
  beforeAll(async () => {
    const st = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
    const X3 = X2.map((v, i) => v * 0.7 + Math.sin(i * 0.9) * 2);
    const TEXT = Array.from({ length: N }, (_, i) => ["alpha beta", "Gamma-delta", "epsilon", "zeta eta theta"][i % 4]! + ` ${i}`);
    data = await createDataset({ id: "g8", rowCount: N, columns: [f("x1", X1), f("x2", X2), f("x3", X3), s("color", COLOR), { meta: { id: "t", name: "t", storedType: "Text", identifierLike: false }, values: TEXT, valid: TEXT.map(() => true) }, f("y", Y)] });
    empty = await createDataset({ id: "g3", rowCount: 0, columns: [f("x1", []), f("x2", []), s("color", []), f("y", [])] });
  });
  const roles8: RoleMap = { x1: "feature", x2: "feature", x3: "feature", color: "feature", t: "feature", y: "target" };

  /** Parameters that legitimately change nothing on this dataset (with the reason). Keep this list short and explained. */
  const NO_EFFECT_HERE: Record<string, string> = {
    "drop_duplicates.keep": "no duplicated row in these data", "flag_duplicates.keep": "no duplicated row in these data", "top_n_rows.keep": "no tie among the values",
    "fill_forward.limit": "every gap is one cell long", "fill_backward.limit": "every gap is one cell long",
    "impute_iterative.maxIter": "one incomplete column: the first round is final", "impute_iterative.order": "one incomplete column: the order does not matter",
    "outliers.method": "no outlier in these data, by any method", "outliers.iqrMultiplier": "no outlier in these data", "outliers.action": "nothing is flagged, so no action applies",
    "outliers_remove_rows.method": "no outlier in these data, by any method", "outliers_remove_rows.iqrMultiplier": "no outlier in these data",
    "outliers_multivariate.nEstimators": "used only by the Isolation Forest method", "outliers_multivariate_remove.nEstimators": "used only by the Isolation Forest method",
    "scale_minmax.clip": "no split: every row is a training row, already inside the range",
    "quantile_transform.nQuantiles": "40 rows: the number of quantiles is the number of rows either way",
    "rank.method": "no tie among the values",
    "one_hot.handleUnknown": "no split: no category is unknown", "one_hot.missing": "the category column has no missing value", "encode_ordinal.handleUnknown": "no split: no category is unknown",
    "text_match.caseSensitive": "the default pattern is empty: it matches every text", "text_case.mode": "no text starts with a space", "text_normalize.mode": "ASCII texts: every normal form is the same",
    "ewm_mean.minPeriods": "0 and 1 give the same values (the first value is always defined)",
    "pca_features.mode": "two complete columns: 95 % of the variance needs both components, as k = 2",
    "variance_threshold.threshold": "every column's variance is above 1",
    "undersample.ratio": "a numeric target: no class to rebalance", "oversample.ratio": "a numeric target: no class to rebalance", "smote.ratio": "a numeric target: no class to rebalance", "smote.k": "a numeric target: no class to rebalance",
    "keep_rows_position.mode": "the default n is above the 40 rows: every row is kept", "keep_rows_position.n": "the default n is above the 40 rows: every row is kept",
    "reorder_columns.position": "every column is selected: moving them all keeps the order",
  };

  /** Another valid value than the default, or null when none can be made generically. */
  function other(p: import("../../src/core/params").ParamSpec): unknown {
    const d = p.default as unknown;
    if (p.type === "bool") return !d;
    if (p.type === "enum") return (p.choices ?? []).find((c) => c !== d) ?? null;
    if (p.type === "number" || p.type === "int") {
      const base = typeof d === "number" ? d : p.min !== undefined ? p.min + 1 : 1;
      const ok = (v: number) => (p.type !== "int" || Number.isInteger(v)) && (p.min === undefined || (p.exclusiveMin ? v > p.min : v >= p.min)) && (p.max === undefined || (p.exclusiveMax ? v < p.max : v <= p.max)) && v !== d;
      return [base * 2, base + 1, base / 2, base - 1, p.min, p.max].find((v) => typeof v === "number" && ok(v)) ?? null;
    }
    return null;
  }

  it("G3: 0 rows through every operation", async () => {
    const crashed: string[] = [];
    for (const op of ALL_OPERATIONS) {
      const s0 = newScript("g3");
      s0.steps.push(makeStep(op.id, [], {} as never));
      try {
        const r = await runPipeline(ex, empty, roles8, s0);
        if (r.output.rowIds.length !== 0 && op.id !== "concat_rows") crashed.push(`${op.id}: ${r.output.rowIds.length} rows out of 0`);
      } catch (e) {
        if (!(e instanceof PipelineRunError)) crashed.push(`${op.id}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    expect(crashed).toEqual([]);
  }, 300_000);

  it("G8: each active parameter, changed, changes the output", async () => {
    /** The columns of the dataset the operation accepts (its types; complete ones when it refuses missing values). */
    const columnsFor = (op: (typeof ALL_OPERATIONS)[number]): string[] => {
      const req = op.columns;
      if (!req) return [];
      const ok = data.columns.filter((c) => c.meta.id !== "y" && (!req.types || req.types.includes(c.meta.storedType)) && !(req.refusesMissing && c.valid.some((v) => !v)));
      return ok.slice(0, req.max ?? ok.length).map((c) => c.meta.id);
    };
    const out = async (op: string, params: Record<string, unknown>) => {
      const s1 = newScript("g8");
      s1.steps.push(makeStep(op, columnsFor(ALL_OPERATIONS.find((o) => o.id === op)!), params as never));
      const r = await runPipeline(ex, data, roles8, s1);
      return JSON.stringify([r.output.columns.map((c) => [c.meta.name, c.values, c.valid]), r.output.rowIds, r.partitions ?? null]);
    };
    const noEffect: string[] = [];
    let tested = 0;
    for (const op of ALL_OPERATIONS) {
      let base: string;
      try {
        base = await out(op.id, {});
      } catch {
        continue; // needs a parameter or an input this dataset does not have (as in No-Code)
      }
      const defaults = Object.fromEntries(op.params.map((p) => [p.name, p.default]));
      for (const p of op.params) {
        if (p.dependsOn && !p.dependsOn.values.includes(defaults[p.dependsOn.name] as never)) continue;
        const v = other(p);
        if (v === null || v === undefined) continue;
        let changed: string;
        try {
          changed = await out(op.id, { [p.name]: v });
        } catch {
          continue; // the other value is refused on this dataset: a refusal is an effect
        }
        tested++;
        if (changed === base && !NO_EFFECT_HERE[`${op.id}.${p.name}`]) noEffect.push(`${op.id}.${p.name} = ${JSON.stringify(v)}`);
      }
    }
    expect(tested).toBeGreaterThan(50);
    expect(noEffect, "parameters with no effect (dropped, or to be listed in NO_EFFECT_HERE with the reason)").toEqual([]);
  }, 600_000);
});
