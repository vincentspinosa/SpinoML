// @vitest-environment jsdom
/** Import buttons on every page — what each accepts, one element's ZIP (with its datasets), several elements refused. */
import "fake-indexeddb/auto";
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace, workspace } from "../../src/ui/store/workspace";
import { addRecord, resetSessionForTests, type SessionRecord } from "../../src/registry/store";
import { recordArchive } from "../../src/ui/download-record";
import { recognizeFile } from "../../src/archive/recognize";
import { ArtifactImport, entryFromElements } from "../../src/ui/components/ArtifactImport/ArtifactImport";
import { addDatasetsToSession } from "../../src/ui/store/add-datasets";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const script = { format: "spinoml-script", formatVersion: "2.1.0", name: "S", steps: [{ op: "standardize" }], output: { mode: "single" } };
let a: CanonicalDataset;
let b: CanonicalDataset;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  a = await createDataset({ id: "a", rowCount: 3, columns: [f("x", [1, 2, 3])] });
  b = await createDataset({ id: "b", rowCount: 3, columns: [f("x", [0, 0.5, 1])] });
});

beforeEach(async () => {
  await resetSessionForTests();
  adoptWorkspace(createWorkspace());
});

const src = { page: "prepare", datasetName: "a.csv", datasetFingerprint: null };
async function scriptRun(): Promise<SessionRecord> {
  const s = await addRecord({ type: "script", source: src, title: "S", slots: { script }, how: "import" });
  const i = await addRecord({ type: "dataset", source: src, title: "a.csv", origin: "import", slots: { dataset: a }, how: "auto" });
  const o = await addRecord({ type: "dataset", source: src, title: "a.csv — full", origin: "script", slots: { dataset: b }, how: "auto" });
  return addRecord({ type: "scriptRun", source: src, title: "S on a.csv", slots: { summary: {} }, refs: { inputs: [i.id], script: [s.id], outputs: [o.id] }, how: "auto" });
}

async function elementsOf(records: SessionRecord[]) {
  const out = [];
  for (const rec of records) {
    const r = await recognizeFile("x.zip", await recordArchive(rec));
    if (r.kind !== "archive") throw new Error("not an archive");
    out.push(...r.contents.elements);
  }
  return out;
}

describe("Import buttons on every page (M9 part 2)", () => {
  it("a script run's ZIP gives the script and its datasets; another view refuses it", async () => {
    const els = await elementsOf([await scriptRun()]);
    const c = entryFromElements(els, ["script", "scriptRun"]);
    expect(c.items.map((i) => i.format)).toEqual(["spinoml-script"]);
    expect(c.datasets.map((d) => d.name).sort()).toEqual(["a.csv", "a.csv — full"]);
    expect(() => entryFromElements(els, ["model"])).toThrow(/script run, not a model configuration/);
  });

  it("several separate elements in one upload are refused", async () => {
    const m1 = await addRecord({ type: "script", source: src, title: "S", slots: { script }, how: "import" });
    const m2 = await addRecord({ type: "script", source: src, title: "T", slots: { script: { ...script, name: "T", steps: [] } }, how: "import" });
    expect(() => entryFromElements([], ["script"])).toThrow(/0 separate elements/);
    const els = await elementsOf([m1, m2]);
    expect(() => entryFromElements(els, ["script"])).toThrow(/2 separate elements: upload a ZIP holding one element/);
  });

  it("datasets join the session once, under new ids when needed", async () => {
    expect(await addDatasetsToSession([{ name: "a.csv", dataset: a }])).toEqual(["a"]);
    expect(await addDatasetsToSession([{ name: "a.csv", dataset: a }, { name: "a.csv", dataset: b }])).toEqual(["a-2"]);
    expect(workspace.value.order.length).toBe(2);
  });

  it("each button states what it accepts, then that SpinoML ZIPs are accepted", () => {
    const m = mount(h(ArtifactImport, { accepted: ["script", "scriptRun"], note: "Accepts: a script.", fileLabel: "Upload", testId: "x", onImport: () => undefined }));
    expect(m.el.querySelector('[data-testid="x-note"]')!.textContent).toBe("Accepts: a script. ZIP files downloaded from SpinoML can be uploaded again here.");
    m.unmount();
    const d = mount(h(ArtifactImport, { accepted: ["fixScript"], fileLabel: "Upload", testId: "y", onImport: () => undefined }));
    expect(d.el.querySelector('[data-testid="y-note"]')!.textContent).toContain("Accepts: Fix script.");
    d.unmount();
  });
});
