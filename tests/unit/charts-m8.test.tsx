// @vitest-environment jsdom
/** MVP plan M8: Visualize Data — plot types listed without data, per-plot redraw, automatic or explicit saving with the main element. */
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
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { setPaletteFromCssText } from "../../src/styles/palette";
import * as tr from "../../src/ui/pages/train/state";
import * as ch from "../../src/ui/pages/charts/state";
import { documentOf } from "../../src/ui/pages/charts/exports";
import { ChartsPage } from "../../src/ui/pages/charts/ChartsPage";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
let ds: CanonicalDataset;

beforeAll(async () => {
  setPaletteFromCssText(fs.readFileSync(path.join(root, "src/styles/palette.css"), "utf8"));
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  wasm.value = st;
  const x = Array.from({ length: 30 }, (_, k) => k);
  ds = await createDataset({ id: "d", rowCount: 30, columns: [f("x", x), f("y", x.map((k) => (k * 5) % 7))] });
});

beforeEach(async () => {
  await resetSessionForTests();
  ch.dashboards.value = {};
  ch.dashboardKey.value = null;
  ch.importedOutputs.value = [];
  tr.trainedModels.value = [];
});

const of = (type: string) => sessionRecords.value.filter((r) => r.type === type);

describe("Visualize Data M8", () => {
  it("without data, plot types are listed but disabled; an attempt says what is needed", async () => {
    adoptWorkspace(createWorkspace());
    const m = mount(h(ChartsPage, {}));
    const sel = q(m.el, "charts-kind-nodata") as HTMLSelectElement;
    expect(sel.disabled).toBe(true);
    expect(sel.options.length).toBeGreaterThan(5);
    expect(q(m.el, "charts-need-data")).toBeNull();
    await m.act(() => (q(m.el, "charts-add-nodata") as HTMLButtonElement).click());
    expect(q(m.el, "charts-need-data")!.textContent).toBe("At least one dataset or data created by a model should be loaded in the session to create a plot");
    m.unmount();
  });

  it("the configuration panel has Display Plot and the redraw checkbox (off by default)", async () => {
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
    const m = mount(h(ChartsPage, {}));
    await m.act(() => (q(m.el, "charts-add") as HTMLButtonElement).click());
    expect((q(m.el, "chart-redraw-0") as HTMLInputElement).checked).toBe(false);
    expect(q(m.el, "chart-draw-0")!.textContent).toBe("Display Plot");
    await m.act(() => (q(m.el, "chart-redraw-0") as HTMLInputElement).click());
    expect(ch.cards.value[0]!.redraw).toBe(true);
    m.unmount();
  });

  it("redraw off: a displayed plot is saved with its main element, once per change", async () => {
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
    const id = ch.addCard("histogram");
    ch.updateCard(id, { columns: ["x"] });
    let card = ch.cards.value.find((c) => c.id === id)!;
    const ctx = ch.contextFor(card)!;
    const p1 = await ch.recordDrawnPlot(card, documentOf(card, ctx));
    expect(p1).not.toBeNull();
    expect(await ch.recordDrawnPlot(card, documentOf(card, ctx))).toBeNull();
    expect(of("plot").length).toBe(1);
    expect(of("visualization").length).toBe(1);
    expect(of("visualization")[0]!.refs!.plot).toEqual([p1!.id]);
    ch.updateCard(id, { columns: ["y"] });
    card = ch.cards.value.find((c) => c.id === id)!;
    expect(await ch.recordDrawnPlot(card, documentOf(card, ctx))).not.toBeNull();
    expect(of("plot").length).toBe(2);
    expect(of("visualization").length).toBe(2);
  });

  it("redraw on: Save plot writes the plot and its main element", async () => {
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
    const id = ch.addCard("histogram");
    ch.updateCard(id, { columns: ["x"], redraw: true });
    const card = ch.cards.value.find((c) => c.id === id)!;
    const doc = documentOf(card, ch.contextFor(card)!);
    const rec = await ch.savePlot(card, doc);
    expect(rec).not.toBeNull();
    expect(await ch.savePlot(card, doc)).toBeNull();
    expect(of("plot").map((r) => r.how)).toEqual(["manual"]);
    expect(of("visualization")[0]!.refs!.plot).toEqual([rec!.id]);
    expect(of("visualization")[0]!.how).toBe("manual");
  });

  it("an uploaded plot is displayed at once, without saving it again; Add a new Plot sits below the plots", async () => {
    adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
    const id = ch.addCard("histogram");
    ch.updateCard(id, { columns: ["x"] });
    const doc = documentOf(ch.cards.value[0]!, ch.contextFor(ch.cards.value[0]!)!);
    const m = mount(h(ChartsPage, {}));
    await m.act(async () => {
      await ch.importChartItems([{ format: "spinoml-chart", value: doc }], "plot.png");
    });
    expect(ch.cards.value.length).toBe(2);
    for (let i = 0; i < 100 && !q(m.el, "chart-exports-1"); i++) await m.act(() => new Promise((r) => setTimeout(r, 20)));
    expect(q(m.el, "chart-exports-1")).not.toBeNull();
    await new Promise((r) => setTimeout(r, 50));
    expect(of("plot").length).toBe(0);
    expect(q(m.el, "charts-add-bottom")!.textContent).toContain("Add a new Plot");
    await m.act(() => (q(m.el, "charts-add-bottom") as HTMLButtonElement).click());
    expect(ch.cards.value.length).toBe(3);
    m.unmount();
  });
});
