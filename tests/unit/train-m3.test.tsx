// @vitest-environment jsdom
/**
 * MVP plan M3: Save Model (dedup with the start-of-training save [D13]), the History records of a
 * training (configuration at start, the three files at the end [D14]), and the imports
 * (configuration → Model section; model + outputs + metrics → "trained" + Results).
 */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import "fake-indexeddb/auto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";
import { loadRecordItems } from "../../src/registry/navigate";
import { readArtifact, type ModelConfigFile, type ModelOutputsFile } from "../../src/registry/formats";
import * as tr from "../../src/ui/pages/train/state";
import { TrainPage } from "../../src/ui/pages/train/TrainPage";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
let ds: CanonicalDataset;
let other: CanonicalDataset;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error("engine");
  wasm.value = s;
  const x = Array.from({ length: 30 }, (_, k) => k);
  ds = await createDataset({ id: "d", rowCount: 30, columns: [f("x", x), f("z", x.map((k) => (k * 7) % 5)), f("y", x.map((k) => 2 * k + 1 + (k % 3) * 0.2))] });
  // Same names, other ids (another file): configurations match columns by name.
  other = await createDataset({ id: "o", rowCount: 30, columns: [f("y", x.map((k) => 3 * k)), f("x", x)] });
});

beforeEach(async () => {
  await resetSessionForTests();
  let ws = addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace;
  ws = addImportedDataset(ws, { name: "other.csv", dataset: other }).workspace;
  adoptWorkspace(ws);
  tr.trainDatasetId.value = "d";
  tr.algorithmId.value = "ridge";
  tr.paramsByAlgorithm.value = {};
  tr.targetChoice.value = "y";
  tr.taskChoice.value = { mode: "auto", value: null };
  tr.featureSelector.value = { mode: "include", explicit: ["x", "z"], rules: [] };
  tr.validationMode.value = "split";
  tr.protocol.value = { kind: "holdout", test: 0.25, stratify: false, shuffle: true };
  tr.fitState.value = null;
  tr.importedModel.value = null;
  tr.importedResults.value = null;
});

const of = (type: string) => sessionRecords.value.filter((r) => r.type === type);

describe("Save Model and the session records of a training", () => {
  it("a saved configuration is not saved again at the start; the end saves the three files", async () => {
    expect(await tr.saveModel()).not.toBeNull();
    expect(await tr.saveModel()).toBeNull();
    await tr.fit();
    expect(tr.fitState.value!.configSkippedSameAs).toBeTruthy();
    expect(of("model").length).toBe(1);
    await until(() => of("training").length === 1);
    const rec = of("training")[0]!;
    expect(rec.slots.sort()).toEqual(["metrics", "model", "outputs"]);
    expect(rec.status).toBe("finished");
    const items = await loadRecordItems(rec);
    expect(items.map((i) => i.format).sort()).toEqual(["spinoml-metrics-report", "spinoml-model", "spinoml-model-outputs"]);
    // Each file passes the import check, as plain JSON.
    for (const it of items) expect(readArtifact(JSON.stringify(it.value), ["training"]).type).toBe("training");
    const out = items.find((i) => i.format === "spinoml-model-outputs")!.value as ModelOutputsFile;
    expect(out.sets[0]!.rowIds.length).toBe(out.sets[0]!.predictions.length);
  });

  it("a changed configuration is saved at the start of training", async () => {
    await tr.saveModel();
    tr.paramsByAlgorithm.value = { ridge: { alpha: 3 } };
    await tr.fit();
    expect(tr.fitState.value!.configSkippedSameAs).toBeNull();
    expect(of("model").map((r) => r.how).sort()).toEqual(["auto", "manual"]);
  });
});

describe("imports", () => {
  it("a configuration fills the Model section by column name on another dataset, and says what is missing", async () => {
    tr.paramsByAlgorithm.value = { ridge: { alpha: 2.5 } };
    const cfg = tr.modelConfigFile()!;
    expect(cfg).toMatchObject({ algorithmId: "ridge", target: "y", features: ["x", "z"] });
    tr.trainDatasetId.value = "o";
    tr.algorithmId.value = null;
    const msg = await tr.importTrainItems([{ format: "spinoml-model-config", value: cfg }], "History");
    expect(msg).toMatch(/not found in this dataset: feature\(s\) z/);
    expect(tr.algorithmId.value).toBe("ridge");
    expect(tr.paramsByAlgorithm.value.ridge).toMatchObject({ alpha: 2.5 });
    const xId = other.columns.find((c) => c.meta.name === "x")!.meta.id;
    expect(tr.featureSelector.value.explicit).toEqual([xId]);
    expect((cfg as ModelConfigFile).format).toBe("spinoml-model-config");
  });

  it("model + outputs + metrics from files or the session: the model is marked trained, the Results panel shows them", async () => {
    await tr.fit();
    await until(() => of("training").length === 1);
    const items = await loadRecordItems(of("training")[0]!);
    tr.fitState.value = null;
    const m = mount(h(TrainPage, {}));
    await m.act(() => tr.importTrainItems(items, "History").then(() => undefined));
    expect(m.el.querySelector('[data-testid="train-imported-model"]')!.textContent).toContain("trained");
    expect(m.el.querySelector('[data-testid="train-imported-results"]')!.textContent).toMatch(/rows of predictions/);
    m.unmount();
  });
});
