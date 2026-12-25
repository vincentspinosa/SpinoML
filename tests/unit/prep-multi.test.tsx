// @vitest-environment jsdom
/** Plan MVP Improvement M5.3 / M5.4: multi-dataset scripts and the Script Builder's states. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "fake-indexeddb/auto";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { activeDataset, addImportedDataset, createWorkspace, setRole } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { workspace, adoptWorkspace } from "../../src/ui/store/workspace";
import { newScript, makeStep } from "../../src/pipeline/serialize";
import { analyzeInputs, duplicateTarget } from "../../src/pipeline/multi";
import * as sb from "../../src/ui/pages/prepare/state";
import { PreparePage } from "../../src/ui/pages/prepare/PreparePage";
import { DEFAULT_OUTPUT } from "../../src/ui/pages/prepare/output";
import { resetSessionForTests } from "../../src/registry/store";
import "../../src/pipeline/ops";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
let d: CanonicalDataset;
let o: CanonicalDataset;
let p: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  d = await createDataset({ id: "d", rowCount: 4, columns: [c("k", ["a", "b", "c", "d"]), f("x", [1, 2, 3, 4]), f("y", [0, 1, 0, 1])] });
  o = await createDataset({ id: "o", rowCount: 3, columns: [c("k", ["a", "b", "c"]), f("z", [10, 20, 30])] });
  p = await createDataset({ id: "p", rowCount: 2, columns: [c("k", ["e", "f"]), f("x", [5, 6]), f("y", [1, 0])] });
});

beforeEach(async () => {
  let ws = addImportedDataset(createWorkspace(), { name: "d.csv", dataset: d }).workspace;
  ws = addImportedDataset(ws, { name: "o.csv", dataset: o }).workspace;
  ws = addImportedDataset(ws, { name: "p.csv", dataset: p }).workspace;
  ws = setRole(ws, "d", "y", "target").workspace;
  adoptWorkspace(ws);
  sb.script.value = newScript("Multi");
  sb.inputRef.value = { id: "d", version: 1 };
  sb.selectedStepId.value = null;
  sb.runState.value = null;
  sb.outputConfig.value = { ...DEFAULT_OUTPUT };
  sb.extraInputs.value = [];
  sb.defaultLetter.value = "A";
  sb.expandedSteps.value = new Set();
  await resetSessionForTests();
});

describe("multi-dataset rules (§2.9)", () => {
  it("one table must remain live before the split and at the end", () => {
    const join = { ...makeStep("join", [], { how: "left", leftKeys: ["k"], rightKeys: ["k"] }), inputs: ["A", "B"] };
    const scale = { ...makeStep("scale_standard", ["x"]), inputs: ["B"] };
    const split = makeStep("split_train_test", [], { test: 0.3, seed: 1 });
    const s = (steps: ReturnType<typeof makeStep>[]) => ({ ...newScript("s"), steps });
    expect(analyzeInputs(s([join]), ["A", "B"]).errors).toEqual([]);
    expect(analyzeInputs(s([scale]), ["A", "B"]).errors[0]).toMatch(/At the end, B is not combined/);
    expect(analyzeInputs(s([split, join]), ["A", "B"]).errors[0]).toMatch(/Before the split, B is not combined/);
    const late = analyzeInputs(s([join, scale]), ["A", "B"]);
    expect(late.stepErrors.get(1)![0]).toMatch(/already combined/);
    expect(analyzeInputs(s([{ ...join, inputs: ["B", "A"] }]), ["A", "B"]).survivor).toBe("B");
  });

  it("Duplicate step shows until the chain of identical steps covers every dataset", () => {
    const st = { ...makeStep("scale_standard", ["x"]), inputs: ["A"] };
    const s = { ...newScript("s"), steps: [st] };
    expect(duplicateTarget(s, 0, ["A"])).toBeNull();
    expect(duplicateTarget(s, 0, ["A", "B", "C"])).toBe("B");
    const two = { ...s, steps: [st, { ...st, id: "s2", inputs: ["B"] }] };
    expect(duplicateTarget(two, 1, ["A", "B", "C"])).toBe("C");
    const all = { ...s, steps: [...two.steps, { ...st, id: "s3", inputs: ["C"] }] };
    expect(duplicateTarget(all, 0, ["A", "B", "C"])).toBeNull();
    expect(duplicateTarget({ ...s, steps: [{ ...makeStep("join"), inputs: ["A", "B"] }] }, 0, ["A", "B"])).toBeNull();
  });

  it("runs: steps on B first, then the join into A, then the split; the output is a version of A", async () => {
    sb.addStep("scale_standard", { columns: ["x"] });
    expect(sb.script.value.steps[0]!.inputs).toBeUndefined();
    expect(sb.addDataset()).toBe("B");
    sb.script.value = { ...sb.script.value, steps: [] };
    const scaleB = sb.addStep("math_ops", { columns: ["z"], params: { operations: ["* 2"] }, inputs: ["B"] });
    expect(sb.script.value.steps[0]!.inputs).toEqual(["B"]);
    const join = sb.addStep("join", { params: { how: "left", leftKeys: ["k"], rightKeys: ["k"] } });
    expect(sb.script.value.steps.find((s) => s.id === join)!.inputs).toEqual(["A", "B"]);
    expect(sb.validation.value!.ok).toBe(true);
    // The join's columns come from B as it is after its own steps.
    await sb.runScript();
    await until(() => sb.runState.value?.status !== "running");
    expect(sb.runState.value!.error).toBeNull();
    const out = activeDataset(workspace.value, "d");
    expect(out.version).toBe(2);
    const z = out.columns.find((x) => x.meta.name === "z")!;
    expect([...z.values].slice(0, 3)).toEqual([20, 40, 60]);
    expect(z.valid[3]).toBe(false);
    expect(scaleB).toBeTruthy();
  });

  it("a one-dataset step's choice becomes the default; Run is blocked with uncombined datasets", () => {
    sb.addDataset();
    sb.addDataset();
    expect(sb.inputLetters.value).toEqual(["A", "B", "C"]);
    const a = sb.addStep("scale_standard", { columns: ["x"] });
    sb.setStepInputs(a, ["C"]);
    const b = sb.addStep("scale_standard", { columns: ["x"] });
    expect(sb.script.value.steps.find((s) => s.id === b)!.inputs).toEqual(["C"]);
    expect(sb.validation.value!.ok).toBe(false);
    expect(sb.validation.value!.inputErrors[0]).toMatch(/B \(o\.csv\), C \(p\.csv\) are not combined/);
    sb.removeExtraInput("C");
    expect(sb.defaultLetter.value).toBe("A");
  });
});

describe("Script Builder states (M5.4)", () => {
  it("empty → grid at the top; steps → Add action under the last step; arrows; collapse; Duplicate step; datasets", async () => {
    const m = mount(h(PreparePage, {}));
    expect(q(m.el, "sb-no-action")!.textContent).toBe("No script action currently selected");
    expect(q(m.el, "sb-categories")).not.toBeNull();
    // A multi-action category opens a dialog.
    await m.act(() => q(m.el, "sb-cat-scaling")!.click());
    expect(q(m.el, "sb-cat-dialog")).not.toBeNull();
    await m.act(() => q(m.el, "sb-add-scale_standard")!.click());
    expect(q(m.el, "sb-cat-dialog")).toBeNull();
    expect(q(m.el, "sb-no-action")).toBeNull();
    expect(q(m.el, "sb-categories")).toBeNull();
    // One step: no arrows; no Duplicate step with one dataset.
    expect(q(m.el, "sb-up-0")).toBeNull();
    expect(q(m.el, "sb-down-0")).toBeNull();
    expect(q(m.el, "sb-dup-0")).toBeNull();
    await m.act(() => q(m.el, "sb-add-action")!.click());
    expect(q(m.el, "sb-categories")).not.toBeNull();
    await m.act(() => q(m.el, "sb-cat-one_hot")!.click());
    // Only the last added step is expanded.
    expect(q(m.el, "sb-step-0")!.querySelector('[data-testid="sb-editor"]')).toBeNull();
    expect(q(m.el, "sb-step-1")!.querySelector('[data-testid="sb-editor"]')).not.toBeNull();
    // Top: only down; bottom: only up.
    expect(q(m.el, "sb-up-0")).toBeNull();
    expect(q(m.el, "sb-down-0")).not.toBeNull();
    expect(q(m.el, "sb-up-1")).not.toBeNull();
    expect(q(m.el, "sb-down-1")).toBeNull();
    await m.act(() => q(m.el, "sb-select-0")!.click());
    expect(q(m.el, "sb-step-0")!.querySelector('[data-testid="sb-editor"]')).not.toBeNull();
    // Datasets: Add dataset, Show info, Remove Dataset; Duplicate step appears with two datasets.
    await m.act(() => q(m.el, "sb-add-dataset")!.click());
    expect(q(m.el, "sb-input-B")!.textContent).toContain("o.csv");
    expect(q(m.el, "sb-dup-0")).not.toBeNull();
    await m.act(() => q(m.el, "sb-info-B")!.click());
    expect(q(m.el, "sb-info-facts")!.textContent).toContain("Rows: 3");
    expect(q(m.el, "sb-info-facts")!.textContent).toContain("Column z: Float");
    await m.act(() => q(m.el, "sb-dup-0")!.click());
    expect(sb.script.value.steps[1]!.inputs).toEqual(["B"]);
    expect(q(m.el, "sb-dup-0")).toBeNull();
    expect(q(m.el, "sb-input-errors")!.textContent).toMatch(/B \(o\.csv\) is not combined/);
    expect((q(m.el, "sb-run") as HTMLButtonElement).disabled).toBe(true);
    await m.act(() => q(m.el, "sb-remove-B")!.click());
    expect(q(m.el, "sb-input-B")).toBeNull();
    // The script's default / modified label and Reset to default, on top of the builder.
    expect(q(m.el, "sb-save-note")).toBeNull();
    const bar = q(m.el, "sb-save-bar")!;
    expect(bar.querySelector('[data-testid="sb-defaults"]')).not.toBeNull();
    expect(bar.compareDocumentPosition(q(m.el, "sb-run")!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    m.unmount();
  });
});
