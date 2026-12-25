// @vitest-environment jsdom
/** UI plan U4 part 1: download helper, result card, automation field, data table, workflow issues, status bar. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { useState } from "preact/hooks";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { answerBundleForTests, downloadFiles, downloadName, readBytes, safeNamePart, sidecarFile } from "../../src/ui/download";
import { unzipStore } from "../../src/project/zip";
import { ResultCard, splitCodes } from "../../src/ui/components/ResultCard";
import { AutomationField, effectiveValue, type AutomationValue, type Detected } from "../../src/ui/components/AutomationField";
import { cellText, columnStats, datetimeText, filterMatcher, viewRows } from "../../src/ui/components/table-model";
import { DataTable } from "../../src/ui/components/DataTable";
import { workflowIssues } from "../../src/ui/components/workflow-issues";
import { t } from "../../src/i18n/translate";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;
const downloads: Array<{ name: string; blob: Blob }> = [];
URL.createObjectURL = ((b: Blob) => {
  downloads.push({ name: "", blob: b });
  return "blob:x";
}) as typeof URL.createObjectURL;
URL.revokeObjectURL = () => undefined;
HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
  downloads[downloads.length - 1]!.name = this.download;
};
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;

const f = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) });
const s = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
let small: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
  small = await createDataset({ id: "s", rowCount: 5, columns: [f("x", [3, null, 1, 10, 2]), s("g", ["b", "a", "c", "a", "b"])] });
});

describe("download helper", () => {
  it("names files <dataset>_v<version>_<operation>_<stamp>.<ext> with safe characters", () => {
    const at = new Date(2026, 11, 20, 4, 5);
    expect(downloadName({ dataset: "my data.csv", version: 3, operation: "scale/standard", ext: "csv", at })).toBe("my data_v3_scale_standard_20261220-0405.csv");
    expect(downloadName({ ext: ".json", at })).toBe("20261220-0405.json");
    expect(safeNamePart("Données & résultats #1")).toBe("Données _ résultats _1");
  });
  it("one file downloads as is; several become ONE zip (when chosen) with unique names and a sidecar", async () => {
    downloads.length = 0;
    answerBundleForTests("zip");
    expect(await downloadFiles([{ name: "a.csv", data: "x\n1\n", mime: "text/csv" }], "bundle")).toEqual(["a.csv"]);
    const side = sidecarFile("a", { dataset: "d", version: 2, fingerprint: "f".repeat(64), files: ["a.csv"] });
    const names = await downloadFiles([{ name: "a.csv", data: "1", mime: "text/csv" }, { name: "a.csv", data: "2", mime: "text/csv" }, side], "bundle");
    expect(names).toEqual(["bundle.zip"]);
    const zip = unzipStore(await readBytes(downloads.at(-1)!.blob));
    expect(zip.map((e) => e.path)).toEqual(["a.csv", "a_2.csv", "a.sidecar.json"]);
    expect(JSON.parse(new TextDecoder().decode(zip[2]!.data)).fingerprint).toBe("f".repeat(64));
    answerBundleForTests(null);
  });
});

describe("result card", () => {
  it("moves requirement codes and the raw log into Details", () => {
    expect(splitCodes("Fitted on 32 rows (F-52). No JS fallback (P-08 / MET-15).")).toEqual(["Fitted on 32 rows. No JS fallback.", ["F-52", "P-08", "MET-15"]]);
    const m = mount(h(ResultCard, { title: "Done", status: "success", codes: ["F-52"], raw: "log line", facts: [{ label: "Rows", value: "32" }] }));
    expect(m.el.querySelector("details")!.textContent).toContain("F-52");
    expect(m.el.querySelector("dl")!.textContent).toContain("32");
    m.unmount();
  });
});

describe("automation field", () => {
  const options = [{ value: ",", label: "comma" }, { value: ";", label: "semicolon" }];
  function Host(props: { det: Detected<string>; amb: "require-choice" | "best-guess"; out: { v: string | null } }) {
    const [st, set] = useState<AutomationValue<string>>({ mode: "auto", value: null });
    props.out.v = effectiveValue(st, props.det, props.amb);
    return h(AutomationField<string>, { label: "Separator", detection: props.det, options, state: st, onChange: set, ambiguity: props.amb, testId: "sep" });
  }
  it("a detected 'none' (null option) is a value under best guess, not a required choice (MVP D4)", async () => {
    const opts = [{ value: null as string | null, label: "none" }, { value: ",", label: "comma" }];
    function NoneHost() {
      const [st, set] = useState<AutomationValue<string | null>>({ mode: "auto", value: null });
      return h(AutomationField<string | null>, { label: "Thousands", detection: { value: null, confidence: 0.5, evidence: "Values like 1.095 may group thousands." }, options: opts, state: st, onChange: set, ambiguity: "best-guess", testId: "th" });
    }
    const m = mount(h(NoneHost, {}));
    expect(m.el.querySelector(".is-required")).toBeNull();
    expect(m.el.querySelector('[data-testid="th-value"]')!.textContent).toBe("none");
    expect(m.el.querySelector(".is-ambiguous")).not.toBeNull();
    m.unmount();
  });

  it("best guess keeps the detected value and flags it; require-choice preselects nothing", async () => {
    const det = { value: ",", confidence: 0.6, evidence: "Both appear 4 times per line." };
    const out = { v: null as string | null };
    let m = mount(h(Host, { det, amb: "best-guess", out }));
    expect(out.v).toBe(",");
    expect(m.el.querySelector('[data-testid="sep-value"]')!.textContent).toBe("comma");
    expect(m.el.querySelector(".is-ambiguous")).not.toBeNull();
    await m.act(() => (m.el.querySelector('[data-testid="sep-change"]') as HTMLElement).click());
    const sel = m.el.querySelector('[data-testid="sep-select"]') as HTMLSelectElement;
    await m.act(() => {
      sel.value = "1";
      sel.dispatchEvent(new Event("change"));
    });
    expect(out.v).toBe(";");
    expect(m.el.textContent).toContain("set by you");
    await m.act(() => (m.el.querySelector('[data-testid="sep-auto"]') as HTMLElement).click());
    expect(out.v).toBe(",");
    m.unmount();
    const out2 = { v: "x" as string | null };
    m = mount(h(Host, { det, amb: "require-choice", out: out2 }));
    expect(out2.v).toBeNull();
    const req = m.el.querySelector('[data-testid="sep-select"]') as HTMLSelectElement;
    expect(req.value).toBe("");
    expect(m.el.textContent).toContain("will not guess");
    m.unmount();
    const out3 = { v: null as string | null };
    m = mount(h(Host, { det: { value: ";", confidence: 1, evidence: "8 per line." }, amb: "require-choice", out: out3 }));
    expect(out3.v).toBe(";");
    m.unmount();
  });
});

describe("table model and data table", () => {
  it("formats cells (datetimes as ISO with or without offset) and filters", () => {
    expect(datetimeText({ epochMs: Date.UTC(2026, 0, 2, 3, 4, 5), offsetMinutes: 60, naive: false })).toBe("2026-01-02T04:04:05+01:00");
    expect(datetimeText({ epochMs: Date.UTC(2026, 0, 2, 3, 4, 5), offsetMinutes: null, naive: true })).toBe("2026-01-02T03:04:05");
    expect(datetimeText({ epochMs: Date.UTC(2026, 0, 2), offsetMinutes: 0, naive: false })).toBe("2026-01-02T00:00:00Z");
    const x = small.columns[0]!;
    expect(cellText(x, 1)).toBe("—");
    const rows = (q: string) => [0, 1, 2, 3, 4].filter(filterMatcher(x, q));
    expect(rows(">2")).toEqual([0, 3]);
    expect(rows("1..3")).toEqual([0, 2, 4]);
    expect(rows("missing")).toEqual([1]);
    expect(rows("!missing")).toEqual([0, 2, 3, 4]);
    expect([0, 1, 2, 3, 4].filter(filterMatcher(small.columns[1]!, "A"))).toEqual([1, 3]);
  });
  it("sorts for display only (numeric through Wasm, missing last both ways); stats on demand", () => {
    const spec = { search: "", filters: {}, visible: ["x", "g"] };
    expect(viewRows(small, ex, { ...spec, sort: { column: "x", dir: "asc" } })).toEqual([2, 4, 0, 3, 1]);
    expect(viewRows(small, ex, { ...spec, sort: { column: "x", dir: "desc" } })).toEqual([3, 0, 4, 2, 1]);
    expect(viewRows(small, ex, { ...spec, sort: { column: "g", dir: "asc" } })).toEqual([1, 3, 0, 4, 2]);
    expect(viewRows(small, ex, { ...spec, search: "c", sort: null })).toEqual([2]);
    expect(small.columns[0]!.values).toEqual([3, 0, 1, 10, 2]); // untouched
    const st = columnStats(small.columns[0]!, ex);
    expect(st).toMatchObject({ missing: 1, min: 1, max: 10, mean: 4 });
    expect(columnStats(small.columns[1]!, ex).distinct).toBe(3);
  });
  it("renders a window of rows only, sorts from the header, filters, hides, jumps, and runs host actions", async () => {
    const n = 5000;
    const big = await createDataset({ id: "b", rowCount: n, columns: [f("v", Array.from({ length: n }, (_, i) => (i * 7919) % n)), s("k", Array.from({ length: n }, (_, i) => `k${i % 7}`))] });
    const actions: string[] = [];
    const m = mount(h(DataTable, { dataset: big, exports: ex, headerActions: [{ id: "rename", label: "Rename" }], onHeaderAction: (a: string, c: string) => actions.push(`${a}:${c}`) }));
    const rowsInDom = () => m.el.querySelectorAll(".dt-row").length;
    expect(rowsInDom()).toBeGreaterThan(0);
    expect(rowsInDom()).toBeLessThan(80);
    await m.act(() => (m.el.querySelector('[data-testid="data-table-h-v"] .dt-sort') as HTMLElement).click());
    expect(m.el.querySelector(".dt-row .dt-cell:nth-child(2)")!.textContent).toBe("0");
    await m.act(() => (m.el.querySelector('[data-testid="data-table-h-v"] .dt-sort') as HTMLElement).click());
    expect(m.el.querySelector(".dt-row .dt-cell:nth-child(2)")!.textContent).toBe(String(n - 1));
    const filt = m.el.querySelector('[data-testid="data-table-f-k"]') as HTMLInputElement;
    await m.act(() => {
      filt.value = "k3";
      filt.dispatchEvent(new Event("input"));
    });
    expect(m.el.querySelector('[data-testid="data-table-count"]')!.textContent).toBe(`${Math.ceil((n - 3) / 7)} of ${n} rows`);
    await m.act(() => (m.el.querySelector('[data-testid="data-table-h-k"] .dt-menu-btn') as HTMLElement).click());
    await m.act(() => (m.el.querySelector('[data-testid="data-table-action-rename"]') as HTMLElement).click());
    expect(actions).toEqual(["rename:k"]);
    await m.act(() => (m.el.querySelector('[data-testid="data-table-h-k"] .dt-menu-btn') as HTMLElement).click());
    await m.act(() => (Array.from(m.el.querySelectorAll(".dt-menu button")).find((b) => b.textContent === "Hide column") as HTMLElement).click());
    expect(m.el.querySelector('[data-testid="data-table-h-k"]')).toBeNull();
    const jump = m.el.querySelector('[data-testid="data-table-jump"]') as HTMLInputElement;
    await m.act(() => {
      jump.value = "nope";
      jump.dispatchEvent(new Event("input"));
    });
    await m.act(() => {
      jump.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    });
    expect(m.el.textContent).toContain("No row has the id");
    expect(big.columns[0]!.values[0]).toBe(0);
    m.unmount();
  });
});

describe("workflow issues", () => {
  it("finds missing values, non-numeric features, unscaled features for scale-sensitive models and class imbalance", async () => {
    const n = 60;
    const ds = await createDataset({
      id: "w",
      rowCount: n,
      columns: [
        f("small", Array.from({ length: n }, (_, i) => (i % 5) * 0.01)),
        f("large", Array.from({ length: n }, (_, i) => (i % 5) * 100 + (i === 3 ? null! : 0))),
        s("city", Array.from({ length: n }, (_, i) => ["a", "b"][i % 2]!)),
        s("y", Array.from({ length: n }, (_, i) => (i < 5 ? "rare" : "common"))),
      ],
    });
    const ids = (ctx: Parameters<typeof workflowIssues>[2]) => workflowIssues(ds, ex, ctx, t).map((i) => i.id);
    expect(ids({ target: "y", scaleSensitive: true })).toEqual(["non_numeric", "unscaled", "imbalance"]);
    expect(ids({ target: "y", scaleSensitive: false })).toEqual(["non_numeric", "imbalance"]);
    expect(ids({ target: "y", features: ["small", "large"], scaleSensitive: true })).toEqual(["unscaled", "imbalance"]);
    const withMissing = await createDataset({ id: "m", rowCount: 3, columns: [f("a", [1, null, 2])] });
    expect(workflowIssues(withMissing, ex, {}, t)[0]!.text).toBe("1 missing value(s) in 1 column(s).");
  });
});
