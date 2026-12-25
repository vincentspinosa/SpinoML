// @vitest-environment jsdom
/** UI plan U4 part 2: parameter form and column selector. */
import { describe, expect, it } from "vitest";
import { h } from "preact";
import { useState } from "preact/hooks";
import { mount } from "../helpers/mount";
import type { ParamSpec, ParamValues } from "../../src/core/params";
import { ParamForm, fieldErrors, labelOf, visibleSpecs } from "../../src/ui/components/ParamForm";
import { ColumnSelector, ResolutionDiff, castTarget, columnProblem, selectionDiff } from "../../src/ui/components/ColumnSelector";
import type { ColumnSelector as Selector } from "../../src/pipeline/selector";
import type { DatasetSchema } from "../../src/pipeline/schema";

const SPECS: ParamSpec[] = [
  { name: "maxDepth", type: "int", default: 5, min: 1, basic: true, doc: "Deepest split level.", nullable: true },
  { name: "criterion", type: "enum", default: "gini", choices: ["gini", "entropy"], basic: true },
  { name: "learningRate", type: "number", default: 0.1, min: 0, exclusiveMin: true },
  { name: "useMomentum", type: "bool", default: false },
  { name: "momentum", type: "number", default: 0.9, min: 0, max: 1, dependsOn: { name: "useMomentum", values: [true] } },
];

function Harness(props: { initial?: ParamValues; personal?: ParamValues; out: { values?: ParamValues } }) {
  const [values, setValues] = useState<ParamValues>(props.initial ?? {});
  const [view, setView] = useState<"basic" | "full">("basic");
  props.out.values = values;
  return h(ParamForm, {
    specs: SPECS,
    values,
    onChange: setValues,
    view,
    onViewChange: setView,
    personalDefaults: props.personal,
  });
}

const input = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLInputElement;

describe("ParamForm", () => {
  it("labels, views and dependsOn", () => {
    expect(labelOf(SPECS[0]!)).toBe("Max depth");
    expect(visibleSpecs(SPECS, {}, "basic").map((s) => s.name)).toEqual(["maxDepth", "criterion"]);
    expect(visibleSpecs(SPECS, {}, "full").map((s) => s.name)).toEqual(["maxDepth", "criterion", "learningRate", "useMomentum"]);
    expect(visibleSpecs(SPECS, { useMomentum: true }, "full").map((s) => s.name)).toContain("momentum");
  });

  it("validates inline and maps errors to fields", () => {
    const errs = fieldErrors(SPECS, { learningRate: 0 });
    expect(Object.keys(errs)).toContain("learningRate");
  });

  it("edits and validates (resetting is the element's one Reset to default, not per field)", async () => {
    const out: { values?: ParamValues } = {};
    const m = mount(h(Harness, { out }));
    expect(m.el.textContent).not.toContain("default: 5");
    expect(m.el.querySelector('[data-testid="param-form-learningRate"]')).toBeNull();
    // one link under the basic parameters shows the others, then fewer again
    expect(input(m.el, "param-form-full").textContent).toMatch(/^Show (\d+ more parameters|1 more parameter)$/);
    expect(m.el.querySelector('[data-testid="param-form-basic"]')).toBeNull();
    await m.act(() => input(m.el, "param-form-full").click());
    expect(input(m.el, "param-form-basic").textContent).toBe("Show fewer parameters");
    const lr = input(m.el, "param-form-learningRate");
    await m.act(() => {
      lr.value = "0";
      lr.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(out.values!.learningRate).toBe(0);
    expect(m.el.querySelector(".param-error")).not.toBeNull();
    expect(m.el.querySelector('[data-testid="param-form-learningRate-save"]')).toBeNull();
    await m.act(() => {
      lr.value = "0.5";
      lr.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(m.el.querySelector(".param-error")).toBeNull();
    expect(m.el.querySelector('[data-testid="param-form-learningRate-save"]')).toBeNull();
    expect(m.el.querySelector('[data-testid="param-form-learningRate-reset"]')).toBeNull();
    // dependsOn: momentum appears when useMomentum is ticked.
    await m.act(() => input(m.el, "param-form-useMomentum").click());
    expect(input(m.el, "param-form-momentum")).not.toBeNull();
    // nullable → "no limit"
    await m.act(() => input(m.el, "param-form-maxDepth-null").click());
    expect(out.values!.maxDepth).toBeNull();
    expect(input(m.el, "param-form-maxDepth").disabled).toBe(true);
    m.unmount();
  });

  it("starts from remembered values; no per-parameter default hint, mark or reset", () => {
    const m = mount(h(Harness, { out: {}, personal: { maxDepth: 8 } }));
    expect(input(m.el, "param-form-maxDepth").value).toBe("8");
    expect(m.el.querySelector('[data-testid="param-form-maxDepth-modified"]')).toBeNull();
    expect(m.el.querySelector('[data-testid="param-form-maxDepth-reset"]')).toBeNull();
    expect(m.el.textContent).not.toContain("default:");
    m.unmount();
  });
});

const SCHEMA: DatasetSchema = {
  columns: [
    { id: "c1", name: "age", type: "Float", missingPct: 0, cardinality: 30 },
    { id: "c2", name: "city", type: "Categorical", missingPct: 12.5, cardinality: 4 },
    { id: "c3", name: "income", type: "Integer", missingPct: 0, cardinality: 40 },
    { id: "c4", name: "label", type: "Integer", missingPct: 0, cardinality: 2 },
    { id: "c5", name: "row_id", type: "Integer", missingPct: 0, cardinality: 40 },
  ],
};
const ROLES = { c1: "feature", c2: "feature", c3: "feature", c4: "target", c5: "id" } as const;

function SelHarness(props: { out: { sel?: Selector }; casts: string[] }) {
  const [sel, setSel] = useState<Selector>({ mode: "include", explicit: [], rules: [] });
  props.out.sel = sel;
  return h(ColumnSelector, { schema: SCHEMA, roles: ROLES, value: sel, onChange: setSel, requirement: { min: 1, types: ["Integer", "Float", "Boolean"] }, onInsertCast: (id: string) => props.casts.push(id) });
}

describe("ColumnSelector", () => {
  it("helpers", () => {
    expect(selectionDiff(["a", "b"], ["b", "c"])).toEqual({ added: ["c"], removed: ["a"] });
    expect(columnProblem(SCHEMA.columns[1]!, { min: 1, types: ["Float"] })).toMatch(/Categorical/);
    expect(columnProblem(SCHEMA.columns[0]!, { min: 1, types: ["Float"] })).toBeNull();
    expect(castTarget({ min: 1, types: ["Integer", "Float"] })).toBe("Float");
  });

  it("pick list, rules, protection and cast fix", async () => {
    const out: { sel?: Selector } = {};
    const casts: string[] = [];
    const m = mount(h(SelHarness, { out, casts }));
    const result = () => m.el.querySelector('[data-testid="colsel-result"]')!.textContent!;
    expect(result()).toContain("Resolves to 0 column(s)");
    expect(m.el.textContent).toContain("12.5% missing");
    await m.act(() => input(m.el, "colsel-c-c1").click());
    expect(out.sel!.explicit).toEqual(["c1"]);
    expect(result()).toContain("Resolves to 1 column(s)");
    // A numeric type rule never picks the target or the ID.
    const add = m.el.querySelector('[data-testid="colsel-add-rule"]') as HTMLSelectElement;
    await m.act(() => {
      add.value = "type";
      add.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(out.sel!.rules).toEqual([{ by: "type", types: ["numeric"] }]);
    expect(result()).toContain("Resolves to 2 column(s)");
    expect(m.el.querySelector('[data-testid="colsel-protected"]')!.textContent).toContain("label");
    // Exclude mode: everything except ticked/matched, still no target/ID.
    await m.act(() => input(m.el, "colsel-mode-exclude").click());
    expect(result()).toContain("Resolves to 1 column(s)");
    expect(result()).toContain("Selected but not accepted by this step: city");
    await m.act(() => input(m.el, "colsel-cast-c2").click());
    expect(casts).toEqual(["c2"]);
    // Invert the shown list.
    await m.act(() => input(m.el, "colsel-invert").click());
    expect(out.sel!.explicit).toEqual(["c2", "c3", "c4", "c5"]);
    m.unmount();
  });

  it("resolution diff asks before running", async () => {
    let ok = 0;
    const m = mount(h(ResolutionDiff, { previous: ["c1"], next: ["c1", "c3"], names: { c3: "income" }, onConfirm: () => ok++, onCancel: () => undefined }));
    expect(m.el.textContent).toContain("Now included: income.");
    await m.act(() => (m.el.querySelector('[data-testid="resolution-diff-confirm"]') as HTMLButtonElement).click());
    expect(ok).toBe(1);
    m.unmount();
    const none = mount(h(ResolutionDiff, { previous: ["c1"], next: ["c1"], names: {}, onConfirm: () => ok++, onCancel: () => undefined }));
    expect(none.el.innerHTML).toBe("");
    none.unmount();
  });
});
