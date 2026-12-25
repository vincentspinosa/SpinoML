// @vitest-environment jsdom
/** MVP plan M5: Visualize Data — imported model outputs as sources, plots from images (D15–D16), Save Plot and export records. */
import "fake-indexeddb/auto";
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import * as tr from "../../src/ui/pages/train/state";
import * as ch from "../../src/ui/pages/charts/state";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";
import { loadRecordItems } from "../../src/registry/navigate";
import { makeChartDocument, serializeChartDocument } from "../../src/charts/document";
import { chartPdf, embedPngText } from "../../src/charts/export-embed";
import { imageKind, readChartImage, NOT_SPINOML_IMAGE } from "../../src/registry/images";
import { NEEDS_FITTED_MODEL } from "../../src/charts/outputs-run";
import { setPaletteFromCssText } from "../../src/styles/palette";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
let data: CanonicalDataset;

// A minimal PNG (signature, IHDR, IEND): the embedding only walks chunks.
function tinyPng(): Uint8Array {
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  const ihdr = [0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0, 0x90, 0x77, 0x53, 0xde];
  const iend = [0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82];
  return new Uint8Array([...sig, ...ihdr, ...iend]);
}

async function waitFor(pred: () => boolean, what: string) {
  for (let i = 0; i < 300; i++) {
    if (pred()) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error(`timed out: ${what}`);
}

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  setPaletteFromCssText(fs.readFileSync(path.join(root, "src/styles/palette.css"), "utf8"));
  const x = Array.from({ length: 60 }, (_, k) => k);
  data = await createDataset({ id: "d", rowCount: 60, columns: [f("x", x), f("z", x.map((k) => (k * 7) % 13)), c("cls", x.map((k) => (k < 30 ? "low" : "high")))] });
});

beforeEach(async () => {
  await resetSessionForTests();
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: data }).workspace);
  ch.dashboards.value = {};
  ch.dashboardKey.value = null;
  ch.importedOutputs.value = [];
  tr.trainedModels.value = [];
  tr.trainDatasetId.value = "d";
  tr.validationMode.value = "split";
  tr.protocol.value = { kind: "holdout", test: 0.25, stratify: true, shuffle: true };
  tr.taskChoice.value = { mode: "auto", value: null };
});

describe("plots from images (D15–D16)", () => {
  const doc = makeChartDocument("histogram", { columns: ["x"] });
  it("PNG, SVG and PDF exported by SpinoML open as the plot; other images are refused", () => {
    const text = serializeChartDocument(doc);
    const png = embedPngText(tinyPng(), text);
    expect(imageKind(png)).toBe("png");
    expect(readChartImage(png).kind).toBe("histogram");
    const svg = new TextEncoder().encode(`<svg xmlns="http://www.w3.org/2000/svg"><metadata id="spinoml-chart">${text.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</metadata></svg>`);
    expect(readChartImage(svg).columns).toEqual(["x"]);
    const pdf = chartPdf(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), 10, 10, 50, 50, text);
    expect(imageKind(pdf)).toBe("pdf");
    expect(readChartImage(pdf).kind).toBe("histogram");
    expect(() => readChartImage(tinyPng())).toThrow(NOT_SPINOML_IMAGE);
    expect(imageKind(new TextEncoder().encode('{"format":"spinoml-chart"}'))).toBeNull();
  });

  it("a data plot opens as a card on the current dashboard", () => {
    ch.addCardFromDocument(doc);
    expect(ch.cards.value.map((x) => [x.kind, x.columns, x.source.type])).toEqual([["histogram", ["x"], "dataset"]]);
  });
});

describe("model outputs as a source (M5.1)", () => {
  it("a training's outputs from the session draw prediction charts; fitted-model charts ask for the model", async () => {
    tr.targetChoice.value = "cls";
    tr.algorithmId.value = "logistic_regression";
    tr.featureSelector.value = { mode: "include", explicit: ["x", "z"], rules: [] };
    await tr.fit();
    expect(tr.fitState.value!.error).toBeNull();
    await waitFor(() => sessionRecords.value.some((r) => r.type === "training" && r.slots.includes("outputs")), "training record");
    const rec = sessionRecords.value.find((r) => r.type === "training")!;
    tr.trainedModels.value = []; // only the imported outputs remain
    const items = await loadRecordItems(rec, ["outputs"]);
    await ch.importChartItems(items, rec.title, rec.id);
    expect(ch.importedOutputs.value.length).toBe(1);
    const src = { type: "outputs" as const, key: ch.importedOutputs.value[0]!.key };
    const kinds = ch.kindsFor(src).map((k) => k.kind);
    expect(kinds).toContain("confusion");
    expect(kinds).toContain("roc");
    expect(kinds).not.toContain("learning_curve");
    expect(kinds).not.toContain("silhouette");
    const id = ch.addCard("confusion", src);
    const card = ch.cards.value.find((x) => x.id === id)!;
    const ctx = ch.contextFor(card)!;
    expect(ctx.dataset?.fingerprint).toBe(data.fingerprint);
    const d = await ch.drawCard(card, ctx);
    expect(d.option).toBeTruthy();
    const roc = await ch.drawCard({ ...card, kind: "roc" }, ctx);
    expect(roc.option).toBeTruthy();
    // Coefficients read the fitted model: blocked until the training's model is attached.
    expect(NEEDS_FITTED_MODEL.has("coefficients")).toBe(true);
    const coef = { ...card, kind: "coefficients" };
    expect(ch.outputsChartBlock(coef)).toMatch(/fitted model/);
    await expect(ch.drawCard(coef, ctx)).rejects.toThrow(/fitted model/);
    const model = (await loadRecordItems(rec, ["model"]))[0]!.value;
    ch.attachModel(src.key, model as never);
    expect(ch.outputsChartBlock(coef)).toBeNull();
    const drawn = await ch.drawCard(coef, ch.contextFor(coef)!);
    expect(drawn.option).toBeTruthy();
  });

  it("with no dataset in the session, the imported outputs get their own dashboard", async () => {
    adoptWorkspace(createWorkspace());
    expect(ch.currentKey.value).toBeNull();
    ch.addImportedOutputs("m", { format: "spinoml-model-outputs", formatVersion: "1", algorithmId: "linear_regression", task: "regression", targetName: "y", labels: null, labelType: null, datasetFingerprint: "nope", sets: [{ name: "test", rowIds: ["a", "b", "c"], yTrue: [1, 2, 3], predictions: [1.1, 1.9, 3.2] }] }, null, null);
    expect(ch.currentKey.value).toBe(ch.OUTPUTS_DASHBOARD);
    const id = ch.addCard();
    const card = ch.cards.value.find((x) => x.id === id)!;
    expect(card.source.type).toBe("outputs");
    const d = await ch.drawCard({ ...card, kind: "pred_vs_actual" }, ch.contextFor(card)!);
    expect(d.option).toBeTruthy();
  });
});

describe("Save Plot and export records (M5.2)", () => {
  it("Save Plot records once; an export after it is not saved again; a changed plot is", async () => {
    const id = ch.addCard("histogram");
    let card = ch.cards.value.find((x) => x.id === id)!;
    card = { ...card, columns: ["x"] };
    const doc = makeChartDocument(card.kind, { columns: card.columns });
    expect(await ch.savePlot(card, doc)).not.toBeNull();
    expect(await ch.savePlot(card, doc)).toBeNull();
    await ch.recordPlotExport(card, doc);
    expect(ch.plotSaveSkipped.value[card.id]).toBe(true);
    await ch.recordPlotExport(card, makeChartDocument(card.kind, { columns: ["z"] }));
    expect(ch.plotSaveSkipped.value[card.id]).toBe(false);
    const plots = sessionRecords.value.filter((r) => r.type === "plot");
    expect(plots.map((r) => r.how).sort()).toEqual(["auto", "manual"]);
    expect(plots[0]!.facts[0]!.label).toBe("Chart");
    // A saved plot comes back as a card.
    const items = await loadRecordItems(plots[0]!, plots[0]!.slots);
    const before = ch.cards.value.length;
    await ch.importChartItems(items, "History");
    expect(ch.cards.value.length).toBe(before + 1);
  });
});
