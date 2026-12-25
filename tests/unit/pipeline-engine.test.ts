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
