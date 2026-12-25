// @vitest-environment jsdom
/** Plan MVP Improvement M4 part 1: dataset problems under the selects, Import scan status and ordering. */
import { describe, expect, it, beforeEach } from "vitest";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { defaultDraftSettings, runImport } from "../../src/ui/pages/import/run-import";
import { DatasetProblems, predictProblems, targetProblems, trainProblems } from "../../src/ui/components/DatasetProblems";
import { fieldStatus, ImportPage } from "../../src/ui/pages/import/ImportPage";
import { commitAll, resetImport, scanning, selectFile } from "../../src/ui/pages/import/state";
import { forgetRemembered } from "../../src/ui/pages/import/memory";
import { adoptWorkspace, workspace } from "../../src/ui/store/workspace";
import { createWorkspace } from "../../src/workspace/workspace";
import { sizeWarnings } from "../../src/ui/store/display";

window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const enc = (s: string) => new TextEncoder().encode(s);
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

async function dataset(csv: string) {
  const out = await runImport(enc(csv), defaultDraftSettings(), {}, "d");
  if (!out.final?.ok) throw new Error("import");
  return out.final.dataset;
}

beforeEach(async () => {
  await commitAll();
  resetImport();
  forgetRemembered();
  adoptWorkspace(createWorkspace());
});

describe("dataset problems (M4.5)", () => {
  it("target: missing values and a single value", async () => {
    const ds = await dataset("x,y,z\n1,5,1\n2,,1\n3,6,1\n");
    expect(targetProblems(ds, "y").map((p) => p.id)).toEqual(["target-missing"]);
    expect(targetProblems(ds, "z").map((p) => p.id)).toEqual(["target-single"]);
    expect(targetProblems(ds, "x")).toEqual([]);
    expect(targetProblems(ds, null)).toEqual([]);
  });

  it("size warnings above the thresholds; Predictions lists what each model lacks", async () => {
    const ds = await dataset("x,y\n1,2\n3,4\n");
    const before = sizeWarnings.value;
    sizeWarnings.value = { ...before, cellWarnProduct: 1 };
    expect(trainProblems(ds, null, { features: ["x"], target: null, scaleSensitive: false }).map((p) => p.id)).toContain("size");
    sizeWarnings.value = before;
    const p = predictProblems(ds, [{ label: "Model A", errors: ["Column “w” is missing."] }, { label: "Model B", errors: [] }]);
    expect(p.map((x) => x.id)).toEqual(["model-Model A"]);
  });

  it("renders the dataset name, the problem and a link to the fixing view; nothing when no problem", async () => {
    const m = mount(h(DatasetProblems, { name: "sales.csv", problems: [{ id: "target-single", text: "single value", fix: "prepare" }] }));
    const li = q(m.el, "dataset-problems-target-single")!;
    expect(li.textContent).toContain("sales.csv");
    expect(li.querySelector(".dataset-problem-text")!.textContent).toBe("single value");
    expect(li.querySelector("a")!.getAttribute("href")).toContain("prepare");
    m.unmount();
    const e = mount(h(DatasetProblems, { name: "x", problems: [] }));
    expect(q(e.el, "dataset-problems")).toBeNull();
    e.unmount();
  });
});

describe("Import scan status (M4.2)", () => {
  it("a successful scan imports, reports the results and links to Preprocessing; the session keeps one element", async () => {
    const m = mount(h(ImportPage, {}));
    await m.act(async () => {
      await selectFile(new File(["a,b\n1,2\n3,4\n"], "s.csv"));
    });
    await until(() => !scanning.value && workspace.value.order.length === 1);
    await m.act(() => undefined);
    expect(q(m.el, "scan-summary")!.textContent).toMatch(/^Scan results: .*detected with confidence\./);
    expect(q(m.el, "scan-success")!.textContent).toContain("imported to session");
    expect(q(m.el, "scan-success-prepare")!.getAttribute("href")).toContain("prepare");
    expect(q(m.el, "scan-running")).toBeNull();
    m.unmount();
  });

  it("orders formatting findings: not found, uncertain, confident, set by hand", () => {
    const d = defaultDraftSettings();
    const det = { encoding: { confidence: 1 }, separator: { confidence: 0.6 }, header: null, decimal: { confidence: 1 }, thousands: null } as never;
    expect(fieldStatus(d, det, "header")).toBe("notFound");
    expect(fieldStatus(d, det, "separator")).toBe("uncertain");
    expect(fieldStatus(d, det, "encoding")).toBe("confident");
    expect(fieldStatus({ ...d, decimal: { mode: "manual", value: "," } } as never, det, "decimal")).toBe("manual");
  });
});
