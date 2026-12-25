// @vitest-environment jsdom
/** UI plan U7 part 1: script builder — categories, editing, validation, undo / redo, run → new version. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "fake-indexeddb/auto";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace, setRole } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { workspace, defaultDatasetId, adoptWorkspace } from "../../src/ui/store/workspace";
import { listOperations } from "../../src/pipeline/registry";
import { newScript } from "../../src/pipeline/serialize";
import { CATEGORIES, categoryOf } from "../../src/ui/pages/prepare/categories";
import * as sb from "../../src/ui/pages/prepare/state";
import { PreparePage } from "../../src/ui/pages/prepare/PreparePage";
import { DEFAULT_OUTPUT, placeSplit, setPart, withMode, SPLIT_STEP_ID } from "../../src/ui/pages/prepare/output";
import { makeStep } from "../../src/pipeline/serialize";
import * as fx from "../../src/ui/pages/prepare/formula";
import { pendingComposition } from "../../src/ui/store/workspace";
import "../../src/pipeline/ops";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
let ds: CanonicalDataset;
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  ds = await createDataset({ id: "d", rowCount: 6, columns: [f("x", [1, 2, null, 4, 5, 6]), f("y", [10, 20, 30, 40, 50, 60]), c("g", ["a", "b", "a", "b", "a", "b"])] });
});

beforeEach(async () => {
  let ws = addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace;
  ws = setRole(ws, "d", "y", "target").workspace;
  adoptWorkspace(ws);
  sb.script.value = newScript("Test");
  sb.undoStack.value = [];
  sb.redoStack.value = [];
  sb.inputRef.value = null;
  sb.selectedStepId.value = null;
  sb.runState.value = null;
  sb.outputConfig.value = { ...DEFAULT_OUTPUT };
  sb.extraInputs.value = [];
  sb.defaultLetter.value = "A";
  sb.expandedSteps.value = new Set();
  await resetSessionForTests();
});

describe("palette categories", () => {
  it("every registered operation belongs to exactly one category", () => {
    const all = CATEGORIES.flatMap((k) => k.ops);
    expect(new Set(all).size).toBe(all.length);
    for (const op of listOperations()) expect(categoryOf(op.id), op.id).toBeDefined();
    for (const id of all) expect(listOperations().some((o) => o.id === id), id).toBe(true);
  });
});

describe("script builder state", () => {
  it("adds, validates, edits, reorders, duplicates, removes, undoes and redoes", () => {
    const a = sb.addStep("impute_simple");
    expect(sb.inputRef.value).toEqual({ id: "d", version: 1 });
    // No columns selected yet: the step has an error.
    expect(sb.validation.value!.steps[0]!.errors.join(" ")).toMatch(/at least 1 column/);
    sb.updateStep(a, { columns: { mode: "include", explicit: ["x"], rules: [] } });
    expect(sb.validation.value!.ok).toBe(true);
    const b = sb.addStep("one_hot", { columns: ["g"] });
    expect(sb.script.value.steps.map((s) => s.id)).toEqual([a, b]);
    // One-hot removes g and adds its indicator columns.
    const ch = sb.schemaChange(sb.stepContexts.value[1]!.schema, sb.stepContexts.value[2]!.schema);
    expect(ch.removed).toEqual(["g"]);
    expect(ch.added.length).toBeGreaterThan(0);
    sb.moveStep(1, 0);
    expect(sb.script.value.steps.map((s) => s.id)).toEqual([b, a]);
    sb.duplicateStep(a);
    expect(sb.script.value.steps.length).toBe(3);
    sb.removeStep(sb.script.value.steps[2]!.id);
    expect(sb.script.value.steps.map((s) => s.id)).toEqual([b, a]);
    sb.undo();
    expect(sb.script.value.steps.length).toBe(3);
    sb.redo();
    expect(sb.script.value.steps.length).toBe(2);
    sb.undo();
    sb.undo();
    sb.undo();
    expect(sb.script.value.steps.map((s) => s.id)).toEqual([a, b]);
  });

  it("runs the script; the output becomes the next version, active, with roles carried over", async () => {
    sb.addStep("impute_simple", { columns: ["x"] });
    sb.addStep("scale_standard", { columns: ["x"] });
    await sb.runScript();
    const r = sb.runState.value!;
    expect(r.status).toBe("done");
    expect(r.savedVersion).toBe(2);
    const e = workspace.value.datasets.get("d")!;
    expect(e.activeVersion).toBe(2);
    expect(e.versions[1]!.scriptId).toBe(sb.script.value.id);
    expect(e.roles.y).toBe("target");
    expect(defaultDatasetId(workspace.value)).toBe("d");
    // The script stays pinned on version 1: a second run does not feed on its own output.
    expect(sb.scriptInput.value!.dataset.version).toBe(1);
    await sb.runScript();
    expect(sb.runState.value!.savedVersion).toBe(3);
    const v = workspace.value.datasets.get("d")!.versions;
    expect(v.map((x) => x.version)).toEqual([1, 2, 3]);
    expect(v[2]!.dataset.columns[0]!.values).toEqual(v[1]!.dataset.columns[0]!.values);
  });

  it("refuses to run with errors", async () => {
    sb.addStep("scale_standard", { columns: ["g"] });
    await expect(sb.runScript()).rejects.toThrow(/Fix the errors/);
  });
});

describe("Prepare page", () => {
  it("palette → step editor → column selection → perform actions → result", async () => {
    const m = mount(h(PreparePage, {}));
    expect(q(m.el, "sb-input").textContent).toContain("d.csv, version 1");
    await m.act(() => q(m.el, "sb-cat-scaling").click());
    await m.act(() => q(m.el, "sb-add-scale_standard").click());
    expect(q(m.el, "sb-editor").textContent).toContain("Standardize");
    expect(q(m.el, "sb-errors-0").textContent).toMatch(/at least 1 column/);
    expect((q(m.el, "sb-run") as HTMLButtonElement).disabled).toBe(true);
    await m.act(() => (q(m.el, "sb-cols-0-c-y") as HTMLInputElement | null)?.click());
    // y is the target: ticking it explicitly is allowed (explicit choice), x is the feature.
    await m.act(() => (q(m.el, "sb-cols-0-c-x") as HTMLInputElement).click());
    await m.act(() => (q(m.el, "sb-cols-0-c-y") as HTMLInputElement).click());
    expect(q(m.el, "sb-effect-0").textContent).toContain("Applies to 1 column(s): x");
    // The grid moves under the last step ("Add action"). One-hot is a one-action category: added directly.
    expect(q(m.el, "sb-categories")).toBeNull();
    await m.act(() => q(m.el, "sb-add-action").click());
    await m.act(() => q(m.el, "sb-cat-one_hot").click());
    expect(q(m.el, "sb-steps").textContent).toContain("One-hot encode");
    await m.act(() => q(m.el, "sb-del-1").click());
    // Search
    await m.act(() => q(m.el, "sb-add-action").click());
    const s = q(m.el, "sb-search") as HTMLInputElement;
    await m.act(() => {
      s.value = "impute";
      s.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(q(m.el, "sb-search-results").textContent).toContain("KNN imputation");
    await m.act(() => q(m.el, "sb-add-impute_simple").click());
    // Added after the selected step (1): move it first, then select x.
    await m.act(() => q(m.el, "sb-up-1").click());
    await m.act(() => (q(m.el, "sb-cols-0-c-x") as HTMLInputElement).click());
    expect((q(m.el, "sb-run") as HTMLButtonElement).disabled).toBe(false);
    await m.act(() => q(m.el, "sb-run").click());
    await until(() => sb.runState.value?.status === "done");
    await m.act(() => undefined);
    expect(q(m.el, "sb-done").textContent).toContain("saved as version 2");
    expect(q(m.el, "sb-run-steps").textContent).toContain("Impute missing values");
    m.unmount();
  });

  it("without a dataset it points to Import", () => {
    adoptWorkspace(createWorkspace());
    const m = mount(h(PreparePage, {}));
    expect(q(m.el, "prep-need-import")).not.toBeNull();
    m.unmount();
  });
});

describe("U7 part 2: download section, scripts, fork, details", () => {
  it("linked percentages always sum to 100", () => {
    const two = withMode(DEFAULT_OUTPUT, "train_test");
    expect(two.parts).toEqual([80, 20]);
    expect(setPart(two, 1, 30).parts).toEqual([70, 30]);
    const three = withMode(DEFAULT_OUTPUT, "train_val_test");
    expect(setPart(three, 0, 60).parts).toEqual([60, 15, 25]);
    expect(setPart(three, 2, 30).parts).toEqual([55, 15, 30]);
    expect(setPart(three, 1, 97).parts).toEqual([2, 97, 1]);
    for (const p of [setPart(three, 0, 99), setPart(three, 1, 0), setPart(two, 0, 150)]) expect(p.parts.reduce((a, b) => a + b, 0)).toBe(100);
  });

  it("places the split after whole-dataset steps and before the first learning step; reports row-mixing steps after it", () => {
    const steps = [makeStep("drop_duplicates", ["g"]), makeStep("scale_standard", ["x"]), makeStep("group_by", ["x"], { keys: ["g"] })];
    const p = placeSplit({ ...newScript("s"), steps }, withMode(DEFAULT_OUTPUT, "train_test"), "y");
    expect(p.splitAt).toBe(1);
    expect(p.pipeline.steps.map((s) => s.opId)).toEqual(["drop_duplicates", "split_train_test", "scale_standard", "group_by"]);
    expect(p.conflicts).toEqual([expect.objectContaining({ stepIndex: 2, moveTo: 1 })]);
    expect(placeSplit({ ...newScript("s"), steps }, DEFAULT_OUTPUT, null).pipeline.steps.length).toBe(3);
  });

  it("train / test run: fitted steps learn on train, parts become datasets (replaced on the next run); fit on all rows after the split is an error", async () => {
    sb.addStep("impute_simple", { columns: ["x"] });
    sb.outputConfig.value = { ...withMode(DEFAULT_OUTPUT, "train_test"), parts: [50, 50], stratify: true, stratifyColumn: "g" };
    expect(sb.placement.value.splitAt).toBe(0);
    expect(sb.stepContexts.value[0]!.afterSplit).toBe(true);
    await sb.runScript();
    const r = sb.runState.value!;
    expect(r.status).toBe("done");
    expect(r.result!.record.steps[1]!.fitRowCount).toBe(3);
    expect(r.partitionIds.map((x) => x.name)).toEqual(["train", "test"]);
    const parts = r.partitionIds.map((x) => workspace.value.datasets.get(x.id)!);
    // Stratified on g (3 a, 3 b): each part keeps both classes.
    for (const e of parts) expect(new Set(e.versions[0]!.dataset.columns.find((k) => k.meta.id === "g")!.values as string[]).size).toBe(2);
    expect(parts.map((e) => e.name)).toEqual(["d.csv — train", "d.csv — test"]);
    expect(parts.map((e) => e.versions[0]!.dataset.rowIds.length)).toEqual([3, 3]);
    expect(parts[0]!.origin).toBe("partition");
    await sb.runScript();
    expect([...workspace.value.datasets.values()].filter((e) => e.origin === "partition").length).toBe(2);
    sb.updateStep(sb.script.value.steps[0]!.id, { fitOn: "all" });
    expect(sb.validation.value!.ok).toBe(false);
    expect(sb.validation.value!.steps.find((x) => x.stepId === sb.script.value.steps[0]!.id)!.errors.join(" ")).toMatch(/leak/);
    expect(sb.validation.value!.steps.some((x) => x.stepId === SPLIT_STEP_ID)).toBe(true);
  });

  it("script file round trip, re-bound by column names on another dataset; saved scripts without duplicates; auto-save on run", async () => {
    sb.addStep("scale_standard", { columns: ["x"] });
    sb.addStep("one_hot", { columns: ["g"] });
    sb.outputConfig.value = withMode(DEFAULT_OUTPUT, "train_val_test");
    const text = sb.scriptFileText();
    expect(JSON.parse(text).columnNames).toEqual({ x: "x", g: "g" });
    // Another dataset: same names, other ids.
    const other = await createDataset({ id: "o", rowCount: 2, columns: [{ ...f("c9", [1, 2]), meta: { id: "c9", name: "x", storedType: "Float", identifierLike: false } }, { ...c("c8", ["a", "b"]), meta: { id: "c8", name: "g", storedType: "Categorical", identifierLike: false, categories: ["a", "b"] } }] });
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "o.csv", dataset: other }).workspace);
    sb.inputRef.value = null;
    sb.outputConfig.value = { ...DEFAULT_OUTPUT };
    const r = sb.loadScriptText(text);
    expect(r.unmatched).toEqual([]);
    expect(sb.script.value.steps.map((s) => s.columns.explicit)).toEqual([["c9"], ["c8"]]);
    expect(sb.outputConfig.value.mode).toBe("train_val_test");
    expect(sb.validation.value!.steps.filter((x) => x.errors.length)).toEqual([]);
    // Saved scripts go to History (a second identical save records nothing)
    expect(await sb.saveScript()).not.toBeNull();
    expect(await sb.saveScript()).toBeNull();
    sb.updateStep(sb.script.value.steps[0]!.id, { enabled: false });
    expect((await sb.saveScript())?.how).toBe("manual");
    expect(sessionRecords.value.filter((r) => r.type === "script").length).toBe(2);
  });

  it("run up to here, fork, details and pandas code on the page", async () => {
    sb.addStep("impute_simple", { columns: ["x"] });
    sb.addStep("scale_standard", { columns: ["x"] });
    await sb.runScript({ untilStep: sb.runIndexOf(0) });
    expect(sb.runState.value!.result!.record.steps.filter((s) => s.enabled && s.ms >= 0).length).toBeGreaterThan(0);
    // The run saves the script, the datasets (input and result, once each) and the script run referencing them (M9).
    expect(sessionRecords.value.map((r) => r.type).sort()).toEqual(["dataset", "dataset", "script", "scriptRun"]);
    expect(sessionRecords.value.find((r) => r.type === "script")!).toMatchObject({ how: "auto" });
    const run = sessionRecords.value.find((r) => r.type === "scriptRun")!;
    expect(run.refs!.inputs!.length).toBe(1);
    expect(run.refs!.outputs!.length).toBe(1);
    expect(run.refs!.script).toEqual([sessionRecords.value.find((r) => r.type === "script")!.id]);
    expect(sessionRecords.value.find((r) => r.id === run.refs!.outputs![0])!.origin).toBe("script");
    const m = mount(h(PreparePage, {}));
    await m.act(() => sb.runScript());
    await m.act(() => undefined);
    expect(q(m.el, "sb-fitted-0").textContent).toMatch(/statistics|fill|value/i);
    await m.act(() => q(m.el, "sb-pandas").click());
    expect(q(m.el, "sb-pandas-code").textContent).toContain("import pandas as pd");
    sb.forkAt(0);
    expect(sb.script.value.name).toBe("Test (fork)");
    expect(sb.script.value.steps.map((s) => s.opId)).toEqual(["impute_simple"]);
    m.unmount();
  });
});

describe("U7 part 3: formulas, row order, combine datasets", () => {
  it("formula helpers: tokens, completions, signatures, error position, did you mean", () => {
    expect(fx.tokenize('log([x]) + 2 * [y] == "a"').filter((t) => t.kind !== "space").map((t) => t.kind)).toEqual(["function", "operator", "column", "operator", "operator", "number", "operator", "column", "operator", "string"]);
    expect(fx.completionsAt("log([", 5, ["x", "y", "xx"]).map((c) => c.insert)).toEqual(["[x]", "[y]", "[xx]"]);
    expect(fx.completionsAt("log([x", 6, ["x", "y", "ax"]).map((c) => c.insert)).toEqual(["[x]", "[ax]"]);
    expect(fx.completionsAt("sq", 2, []).map((c) => c.insert)).toEqual(["sqrt("]);
    expect(fx.signatureAt("clip([x], 0, ", 13)).toMatch(/^clip\(x, low, high\)/);
    expect(fx.signatureAt("log(1) + ", 9)).toBeNull();
    expect(fx.errorPosition("Value expected (char 7)")).toBe(6);
    expect(fx.suggestions("lgo([prce])", ["price", "y"])).toEqual([
      { wrong: "lgo", right: "log", kind: "function" },
      { wrong: "prce", right: "price", kind: "column" },
    ]);
    expect(fx.applySuggestion("lgo([prce]) + lgo(1)", { wrong: "lgo", right: "log", kind: "function" })).toBe("log([prce]) + log(1)");
    expect(fx.freeName("x", ["x", "x_2"])).toBe("x_3");
  });

  it("formula step: functions list, live preview, did you mean, existing name kept until the user chooses", async () => {
    const id = sb.addStep("expression", { params: { formula: "sqrt([y])", name: "y_root" } });
    const m = mount(h(PreparePage, {}));
    expect(q(m.el, "expr-allowlist")).not.toBeNull();
    expect(q(m.el, "expr-fn-gamma")).not.toBeNull();
    expect(q(m.el, "expr-fn-log")).not.toBeNull();
    expect(q(m.el, "expr-preview").textContent).toContain("6 value(s)");
    sb.updateStep(id, { params: { formula: "sqrt([yy])", name: "y_root" } });
    await m.act(() => undefined);
    expect(q(m.el, "fx-did-yy").textContent).toContain("Did you mean “y”?");
    // Name already taken: an error, and two explicit choices.
    sb.updateStep(id, { params: { formula: "sqrt([y])", name: "x" } });
    await m.act(() => undefined);
    expect(sb.validation.value!.ok).toBe(false);
    expect(q(m.el, "fx-exists-0").textContent).toContain("already named “x”");
    await m.act(() => q(m.el, "fx-replace-0").click());
    expect(sb.script.value.steps.map((s) => s.opId)).toEqual(["drop_columns", "expression"]);
    expect(sb.validation.value!.ok).toBe(true);
    // Add another formula
    sb.selectedStepId.value = id;
    await m.act(() => undefined);
    await m.act(() => q(m.el, "fx-another-1").click());
    expect(sb.script.value.steps.map((s) => s.opId)).toEqual(["drop_columns", "expression", "expression"]);
    m.unmount();
  });

  it("order-dependent steps: the order column is a role; the run waits for the confirmation", async () => {
    sb.addStep("lag", { columns: ["x"] });
    expect(sb.runBlockers.value).toEqual(["order"]);
    const m = mount(h(PreparePage, {}));
    expect(q(m.el, "prep-order-gate").textContent).toContain("no order column is set");
    expect((q(m.el, "sb-run") as HTMLButtonElement).disabled).toBe(true);
    const sel = q(m.el, "sb-order-col-0") as HTMLSelectElement;
    await m.act(() => {
      sel.value = "x";
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(workspace.value.datasets.get("d")!.roles.x).toBe("time");
    expect(q(m.el, "prep-order-gate").textContent).toContain("order column is “x”");
    await m.act(() => q(m.el, "sb-order-confirm-0").click());
    expect(sb.runBlockers.value).toEqual([]);
    m.unmount();
  });

  it("Combine datasets on the Datasets page opens the step with its input datasets", async () => {
    const other = await createDataset({ id: "o", rowCount: 2, columns: [f("x", [7, 8]), f("y", [1, 2]), c("g", ["a", "b"])] });
    workspace.value = addImportedDataset(workspace.value, { name: "o.csv", dataset: other }).workspace;
    pendingComposition.value = { kind: "concat", inputs: ["d", "o"] };
    const m = mount(h(PreparePage, {}));
    await m.act(() => undefined);
    expect(pendingComposition.value).toBeNull();
    const st = sb.script.value.steps.at(-1)!;
    expect(st.opId).toBe("concat_rows");
    expect(st.params.others).toEqual(["o"]);
    expect(sb.scriptInput.value!.entry.id).toBe("d");
    await m.act(() => sb.runScript());
    expect(sb.runState.value!.result!.output.rowIds.length).toBe(8);
    m.unmount();
  });
});
