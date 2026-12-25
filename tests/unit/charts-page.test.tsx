// @vitest-environment jsdom
/** UI plan U11: Charts — dashboard cards (data and model charts), facets, exports carrying the chart document. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { setPaletteFromCssText } from "../../src/styles/palette";
import { chartPdf, embedPngText, readPdfChart, readPngText } from "../../src/charts/export-embed";
import { parseChartDocument } from "../../src/charts/document";
import * as tr from "../../src/ui/pages/train/state";
import * as ch from "../../src/ui/pages/charts/state";
import { documentOf, optionCsv, svgOf } from "../../src/ui/pages/charts/exports";
import { ChartsPage } from "../../src/ui/pages/charts/ChartsPage";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const c = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });
let ds: CanonicalDataset;

// Smallest valid PNG (1×1) for the tEXt round trip.
const PNG = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="), (ch) => ch.charCodeAt(0));

beforeAll(async () => {
  setPaletteFromCssText(fs.readFileSync(path.join(root, "src/styles/palette.css"), "utf8"));
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  const x = Array.from({ length: 40 }, (_, k) => k);
  ds = await createDataset({ id: "d", rowCount: 40, columns: [f("x", x), f("y", x.map((k) => 2 * k + (k % 4))), c("grp", x.map((k) => (k % 2 ? "odd" : "even")))] });
});

beforeEach(() => {
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
  ch.dashboards.value = {};
  ch.dashboardKey.value = null;
  tr.trainedModels.value = [];
});

describe("chart export embedding", () => {
  it("PNG tEXt and PDF carry the chart document and read it back", () => {
    const text = JSON.stringify({ kind: "histogram", note: "é ü — ok" });
    const png = embedPngText(PNG, text);
    expect(png.length).toBeGreaterThan(PNG.length);
    expect(JSON.parse(readPngText(png)!)).toEqual(JSON.parse(text));
    expect(readPngText(PNG)).toBeNull();
    const pdf = chartPdf(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), 10, 10, 85, 60, text);
    const head = new TextDecoder().decode(pdf.slice(0, 8));
    expect(head.startsWith("%PDF-")).toBe(true);
    expect(JSON.parse(readPdfChart(pdf)!)).toEqual(JSON.parse(text));
  });
});

describe("Charts dashboard", () => {
  it("cards: add, update, duplicate, move, remove; dashboards per dataset", () => {
    const id = ch.addCard("histogram");
    ch.updateCard(id, { columns: ["x"], title: "X" });
    ch.duplicateCard(id);
    expect(ch.cards.value.map((k) => k.title)).toEqual(["X", "X (copy)"]);
    ch.updateCard(ch.cards.value[1]!.id, { title: "copy" });
    ch.moveCard(ch.cards.value[1]!.id, -1);
    expect(ch.cards.value.map((k) => k.title)).toEqual(["copy", "X"]);
    ch.removeCard(id);
    expect(ch.cards.value.map((k) => k.title)).toEqual(["copy"]);
    expect(ch.kindsFor({ type: "dataset", id: "d", version: null }).some((k) => k.kind === "histogram")).toBe(true);
    expect(ch.kindsFor({ type: "dataset", id: "d", version: null }).some((k) => k.kind === "residuals_vs_fitted")).toBe(false);
  });

  it("draws a data chart, a faceted chart, and exports values, SVG with the document", async () => {
    const id = ch.addCard("scatter");
    ch.updateCard(id, { columns: ["x", "y"] });
    const card = ch.cards.value[0]!;
    const ctx = ch.contextFor(card)!;
    expect(ch.manualReason(card, ctx)).toBeNull();
    const d = await ch.drawCard(card, ctx);
    const csv = optionCsv(d.option);
    expect(csv.split("\n")[0]).toMatch(/^series,type,index,v1/);
    expect(csv.trim().split("\n").length).toBeGreaterThanOrEqual(41);
    const svg = svgOf(card, d.option, ctx);
    expect(svg).toContain("<svg");
    const doc = documentOf(card, ctx);
    expect(doc.kind).toBe("scatter");
    expect(parseChartDocument(JSON.stringify(doc)).kind).toBe("scatter");
    ch.updateCard(id, { facetBy: "grp" });
    const faceted = await ch.drawCard(ch.cards.value[0]!, ctx);
    expect(JSON.stringify(faceted.option)).toContain("odd");
  });

  it("model charts come from a model trained in the session", async () => {
    tr.trainDatasetId.value = "d";
    tr.validationMode.value = "split";
    tr.protocol.value = { kind: "holdout", test: 0.25, stratify: false, shuffle: true };
    tr.taskChoice.value = { mode: "auto", value: null };
    tr.targetChoice.value = "y";
    tr.algorithmId.value = "linear_regression";
    tr.featureSelector.value = { mode: "include", explicit: ["x"], rules: [] };
    await tr.fit();
    const m = tr.trainedModels.value[0]!;
    const src = { type: "run" as const, modelId: m.id };
    const kinds = ch.kindsFor(src).map((k) => k.kind);
    expect(kinds).toContain("residuals_vs_fitted");
    const id = ch.addCard("residuals_vs_fitted", src);
    const card = ch.cards.value.find((k) => k.id === id)!;
    const d = await ch.drawCard(card, ch.contextFor(card)!);
    expect(d.option).toBeTruthy();
  });

  it("the page shows cards with their controls", async () => {
    const m = mount(h(ChartsPage, {}));
    const el = m.el;
    expect(el.querySelector('[data-testid="charts-page"]')).toBeTruthy();
    await m.act(() => (el.querySelector('[data-testid="charts-add"]') as HTMLButtonElement).click());
    expect(el.querySelector('[data-testid="chart-card-0"]')).toBeTruthy();
    expect(el.querySelector('[data-testid="chart-kind-0"]')).toBeTruthy();
    expect(el.querySelector('[data-testid="chart-source-0"]')).toBeTruthy();
    m.unmount();
  });
});
