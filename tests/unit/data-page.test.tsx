// @vitest-environment jsdom
/** UI plan U5: CSV export, schema diff, data workspace page (datasets, versions, profile, composition). */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { datasetToCsv, csvExportProblems, schemaDiff } from "../../src/dataset/csv-export";
import { addImportedDataset, commitVersion, createWorkspace, setRole } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { workspace, adoptWorkspace, duplicateEntry } from "../../src/ui/store/workspace";
import { inputRef } from "../../src/ui/pages/prepare/state";
import { route, startRouter, hrefOf } from "../../src/ui/router";
import { readBytes } from "../../src/ui/download";
import { DataPage, lineageText, scannedCsvOptions } from "../../src/ui/pages/data/DataPage";
import { profileCsv } from "../../src/ui/pages/data/ProfileView";
import { computeProfileTable } from "../../src/charts/compute";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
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
const s = (id: string, name: string, v: string[]): ColumnData => ({ meta: { id, name, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
const i = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Integer", identifierLike: false }, values: v.map(BigInt), valid: v.map(() => true) });
let a: CanonicalDataset;
let b: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  a = await createDataset({ id: "a", rowCount: 6, columns: [f("x", [1.5, null, 3, 4, 5, 6]), f("y", [2, 4, 6, 8, 10, 13]), s("label", "label", ["p", "q", "p", "p", "q", "p"])] });
  b = await createDataset({ id: "b", rowCount: 3, columns: [f("x", [1, 2, 3]), i("y", [1, 2, 3])] });
});

const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement;

describe("CSV export", () => {
  it("writes exact values, quotes when needed and honours the options", async () => {
    const d = await createDataset({ id: "c", rowCount: 2, columns: [f("v", [1.25, null]), s("t", 'a "b"', ["x;y", " z"]), i("n", [9007199254740993, -1])] });
    d.columns[2]!.values = [9007199254740993n, -1n];
    expect(datasetToCsv(d)).toBe('v,"a ""b""",n\n1.25,x;y,9007199254740993\n," z",-1\n');
    expect(datasetToCsv(d, { separator: ";", decimal: ",", naToken: "NA", includeRowIds: true })).toBe('row_id;v;"a ""b""";n\nr000000001;1,25;"x;y";9007199254740993\nr000000002;NA;" z";-1\n');
    expect(datasetToCsv(d, { bom: true, lineEnding: "\r\n" }).startsWith("\uFEFFv,")).toBe(true);
    expect(csvExportProblems({ separator: ",", decimal: ",", naToken: "", includeRowIds: false, bom: false, lineEnding: "\n" })).toHaveLength(1);
    expect(() => datasetToCsv(d, { decimal: "," })).toThrow(/comma/);
  });
  it("downloads use the CSV format learned at the scan, through the datasets made from it", () => {
    const base = { separator: ",", decimal: ".", naToken: "", includeRowIds: false, bom: false, lineEnding: "\n" } as const;
    const scanned = { importRecord: { settings: { separator: ";", decimal: "," } }, lineage: { parentId: null } } as never;
    const child = { id: "c", lineage: { parentId: "p" } } as never;
    const ws = { datasets: new Map([["p", scanned]]) } as never;
    expect(scannedCsvOptions(ws, scanned, base)).toMatchObject({ separator: ";", decimal: "," });
    expect(scannedCsvOptions(ws, child, base)).toMatchObject({ separator: ";", decimal: "," });
    const commaBoth = { importRecord: { settings: { separator: ",", decimal: "," } }, lineage: { parentId: null } } as never;
    expect(scannedCsvOptions(ws, commaBoth, base)).toMatchObject({ separator: ",", decimal: "." });
    expect(scannedCsvOptions(ws, { id: "x", lineage: { parentId: null } } as never, base)).toEqual(base);
  });
  it("schema diff", () => {
    const df = schemaDiff(a, b);
    expect(df.onlyA).toEqual(["label"]);
    expect(df.typeChanged).toEqual([{ name: "y", a: "Float", b: "Integer" }]);
    expect(df.same).toEqual(["x"]);
    expect([df.rowsA, df.rowsB]).toEqual([6, 3]);
  });
  it("profile CSV", () => {
    const csv = profileCsv(computeProfileTable((wasm.value as unknown as { exports: never }).exports, a));
    expect(csv.split("\n")[0]).toMatch(/^column,kind,count,missing/);
    expect(csv).toContain("x,numeric,5,1,");
    expect(csv).toContain("label,categorical,6,0,");
  });
});

describe("Data page", () => {
  it("lists datasets, renames, duplicates, downloads, compares and deletes; no active dataset", async () => {
    startRouter();
    let ws = addImportedDataset(createWorkspace(), { name: "first.csv", dataset: a }).workspace;
    ws = addImportedDataset(ws, { name: "second.csv", dataset: b }).workspace;
    adoptWorkspace(ws);
    const m = mount(h(DataPage, {}));
    expect(q(m.el, "data-row-a").textContent).toContain("Imported from first.csv");
    expect(q(m.el, "data-row-a").textContent).not.toContain("active");
    expect(m.el.querySelector('[data-testid^="data-activate-"]')).toBeNull();
    // the dataset explored below is chosen with a select; Profile is shown first
    const pick = q(m.el, "data-detail-select") as HTMLSelectElement;
    expect([...pick.options].map((o) => o.textContent)).toEqual(["first.csv", "second.csv"]);
    expect(q(m.el, "data-tab-profile").getAttribute("aria-selected")).toBe("true");
    await m.act(() => {
      pick.value = "b";
      pick.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect((q(m.el, "data-detail-select") as HTMLSelectElement).value).toBe("b");
    // rename
    await m.act(() => q(m.el, "data-rename-a").click());
    const inp = q(m.el, "data-rename-input-a") as HTMLInputElement;
    await m.act(() => {
      inp.value = "Patients";
      inp.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await m.act(() => q(m.el, "data-rename-ok-a").click());
    expect(workspace.value.datasets.get("a")!.name).toBe("Patients");
    // duplicate → derived entry with lineage
    await m.act(async () => {
      await duplicateEntry("a");
    });
    const copy = workspace.value.datasets.get("a-2")!;
    expect(copy.name).toBe("Patients (copy)");
    expect(lineageText(workspace.value, copy)).toContain("Derived from Patients, version 1");
    // download: no CSV options here; a dataset without a scan uses the Settings' CSV format
    downloads.length = 0;
    expect(q(m.el, "data-export-options")).toBeNull();
    await m.act(() => q(m.el, "data-download-b").click());
    expect(downloads[0]!.name).toMatch(/^spinoml_dataset_second_v1_\d{8}-\d{4}\.csv$/);
    expect(new TextDecoder().decode(await readBytes(downloads[0]!.blob))).toBe("x,y\n1.0,1\n2.0,2\n3.0,3\n"); // x is Float: integral values keep ".0" (export → import keeps the type)
    // compare schemas
    await m.act(() => q(m.el, "data-compare").click());
    expect(q(m.el, "schema-diff").textContent).toContain("Only in Patients: label");
    // delete (the copy derives from "a": the dialog warns)
    await m.act(() => q(m.el, "data-delete-a").click());
    expect(q(m.el, "data-delete-dialog").textContent).toContain("Patients (copy)");
    await m.act(() => q(m.el, "data-delete-confirm").click());
    expect(workspace.value.datasets.has("a")).toBe(false);
    expect(workspace.value.datasets.has("a-2")).toBe(true);
    m.unmount();
  });

  it("version timeline: compare, view, start a new script from a version", async () => {
    const a2 = await createDataset({ id: "a", rowCount: 6, version: 2, parentFingerprint: a.fingerprint, columns: [a.columns[0]!, a.columns[1]!] });
    let ws = addImportedDataset(createWorkspace(), { name: "first.csv", dataset: a }).workspace;
    ws = commitVersion(ws, "a", a2, { note: "Dropped label", scriptId: "s1", stepIndex: 0 });
    adoptWorkspace(ws);
    window.location.hash = "#/data";
    const m = mount(h(DataPage, {}));
    await m.act(() => q(m.el, "data-tab-versions").click());
    expect(q(m.el, "version-2").textContent).toContain("Dropped label");
    expect(q(m.el, "version-2").textContent).toContain("latest");
    expect(q(m.el, "version-2").textContent).toContain("script s1, step 1");
    await m.act(() => (q(m.el, "version-compare-1") as HTMLInputElement).click());
    await m.act(() => (q(m.el, "version-compare-2") as HTMLInputElement).click());
    expect(q(m.el, "schema-diff").textContent).toContain("Only in Version 1: label");
    await m.act(() => q(m.el, "version-view-1").click());
    expect(m.el.textContent).toContain("Showing version 1.");
    expect(q(m.el, "data-table")).not.toBeNull();
    await m.act(() => q(m.el, "data-tab-versions").click());
    await m.act(() => q(m.el, "version-start-1").click());
    expect(inputRef.value).toEqual({ id: "a", version: 1 });
    expect(workspace.value.datasets.get("a")!.activeVersion).toBe(2);
    await until(() => route.value.name === "prepare");
    m.unmount();
  });

  it("profile and composition entry points", async () => {
    let ws = addImportedDataset(createWorkspace(), { name: "first.csv", dataset: a }).workspace;
    ws = setRole(ws, "a", "label", "target").workspace;
    ws = addImportedDataset(ws, { name: "second.csv", dataset: b }).workspace;
    adoptWorkspace(ws);
    window.location.hash = "#/data";
    await until(() => route.value.name === "data");
    const m = mount(h(DataPage, {}));
    // the explorer starts on the last imported dataset; the select switches to another
    expect((q(m.el, "data-detail-select") as HTMLSelectElement).value).toBe("b");
    await m.act(() => {
      const pick = q(m.el, "data-detail-select") as HTMLSelectElement;
      pick.value = "a";
      pick.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await m.act(() => q(m.el, "data-tab-profile").click());
    expect(q(m.el, "profile-numeric").textContent).toContain("x");
    expect(q(m.el, "profile-categorical").textContent).toContain("label");
    expect(q(m.el, "profile-balance").textContent).toContain("p");
    downloads.length = 0;
    await m.act(() => q(m.el, "profile-json").click());
    const doc = JSON.parse(new TextDecoder().decode(await readBytes(downloads[0]!.blob)));
    expect(doc.format).toBe("spinoml-profile");
    expect(doc.classBalance.classes[0]).toEqual({ label: "p", count: 4 });
    // combining datasets lives in Preprocessing; the Datasets view only points there
    expect(m.el.querySelector('[data-testid="data-compose"]')).toBeNull();
    expect(q(m.el, "data-compose-note").textContent).toContain("To combine datasets, go to Preprocessing");
    expect(q(m.el, "data-compose-link").getAttribute("href")).toBe(hrefOf("prepare"));
    m.unmount();
  });

  it("empty state links to Import", () => {
    adoptWorkspace(createWorkspace());
    const m = mount(h(DataPage, {}));
    expect(q(m.el, "data-go-import")).not.toBeNull();
    m.unmount();
  });
});
