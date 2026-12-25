// @vitest-environment jsdom
/** MVP plan 2.1–2.3: artifact formats and the type check, the in-memory session registry (dedup, downloads), the upload component. */
import { beforeEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { canonicalJson, contentHash } from "../../src/registry/canonical";
import { collectionText, formatOf, isCollection, modelJsonText, readArtifact, ArtifactTypeError } from "../../src/registry/formats";
import { addRecord, clearSession, getSlot, markDownloaded, notDownloaded, sessionRecords, resetSessionForTests, saveAuto, saveExplicit } from "../../src/registry/store";
import { ArtifactImport } from "../../src/ui/components/ArtifactImport/ArtifactImport";
import { notifications } from "../../src/ui/store/notifications";
import { parseModelFile, buildModelFile } from "../../src/models/bundle";

const script = { kind: "spinoml-script", schemaVersion: "2.1.0", id: "s1", name: "S", steps: [], output: { mode: "full", percentages: [100], stratifyBy: false, seed: "0" } };
const chart = { format: "spinoml-chart", version: 1, kind: "histogram", columns: ["x"], groupBy: null, options: {} };
const source = { page: "prepare", datasetName: "d.csv", datasetFingerprint: "abcdef0123456789" };

beforeEach(async () => {
  await resetSessionForTests();
});

describe("formats [D17]", () => {
  it("a file of another type is refused with a clear message; a collection is detected by its first key", () => {
    expect(readArtifact(JSON.stringify(script), ["script"]).items[0]!.format).toBe("spinoml-script");
    expect(() => readArtifact(JSON.stringify(chart), ["script"])).toThrow(/This file is a plot, not a preprocessing script/);
    expect(() => readArtifact("{}", ["script"])).toThrow(/not written by SpinoML/);
    expect(() => readArtifact("not json", ["plot"])).toThrow(ArtifactTypeError);
    const coll = collectionText("plot", [chart, chart]);
    expect(isCollection(JSON.parse(coll))).toBe(true);
    const r = readArtifact(coll, ["plot"]);
    expect(r).toMatchObject({ collection: true, type: "plot" });
    expect(r.items.length).toBe(2);
    expect(() => readArtifact(coll, ["script"])).toThrow(/holds 2 plot\(s\), not a preprocessing script/);
    // A collection whose items are of another type is refused too.
    expect(() => readArtifact(collectionText("plot", [script]), ["plot"])).toThrow(/not plots/);
  });

  it("model files are plain JSON with format first [D11], still read by the model reader", async () => {
    const file = await buildModelFile({ algorithmId: "linear_regression", algorithmState: { kind: "linear", coef: [1, 2], intercept: 0.5, rank: 2, fitIntercept: true, alpha: 0 }, featureNames: ["a", "b"], targetName: "y" });
    const text = modelJsonText(file);
    expect(Object.keys(JSON.parse(text))[0]).toBe("format");
    expect(formatOf(JSON.parse(text))).toBe("spinoml-model");
    await expect(parseModelFile(text, "m.json")).resolves.toBeTruthy();
  });

  it("canonical JSON: key order does not change the content hash", async () => {
    expect(canonicalJson({ b: 1, a: { d: 2n, c: [1] } })).toBe('{"a":{"c":[1],"d":"2"},"b":1}');
    expect(await contentHash({ x: 1, y: 2 })).toBe(await contentHash({ y: 2, x: 1 }));
  });
});

describe("session registry", () => {
  it("records with separate slots, newest first, in memory only; downloads are tracked", async () => {
    const a = await addRecord({ type: "script", source, title: "A", slots: { script }, how: "manual" });
    const b = await addRecord({ type: "plot", source, title: "B", slots: { chart }, how: "auto" });
    await addRecord({ type: "dataset", source, title: "C", slots: { dataset: { x: 1 } }, how: "import" });
    expect(sessionRecords.value.map((r) => r.title)).toEqual(["C", "B", "A"]);
    expect(await getSlot(a.id, "script")).toEqual(script);
    // Imported elements are already kept by the user; created ones are not until downloaded.
    expect(notDownloaded.value.map((r) => r.id)).toEqual([b.id, a.id]);
    markDownloaded([a.id]);
    expect(notDownloaded.value.map((r) => r.id)).toEqual([b.id]);
    clearSession();
    expect(sessionRecords.value).toEqual([]);
    expect(notDownloaded.value).toEqual([]);
  });

  it("dedup [D13]: an automatic save equal to the last explicit save is skipped; an identical explicit save is not repeated", async () => {
    const first = await saveExplicit("prepare/script", { type: "script", source, title: "S", slots: { script } });
    expect(first).not.toBeNull();
    expect(await saveExplicit("prepare/script", { type: "script", source, title: "S", slots: { script } })).toBeNull();
    const auto = await saveAuto("prepare/script", { type: "script", source, title: "S", slots: { script } });
    expect(auto.record).toBeNull();
    expect(auto.skippedSameAs).toBe(first!.createdAt);
    const changed = await saveAuto("prepare/script", { type: "script", source, title: "S", slots: { script: { ...script, name: "S2" } } });
    expect(changed.record).not.toBeNull();
    // Another page's explicit save does not count.
    expect((await saveAuto("train/model", { type: "model", source, title: "M", slots: { config: { format: "spinoml-model-config" } } })).record).not.toBeNull();
  });
});

describe("Upload (2.3)", () => {
  it("the file input refuses another type; there is no History button", async () => {
    const got: unknown[] = [];
    const m = mount(h(ArtifactImport, { accepted: ["script"], fileLabel: "Upload Script (JSON)", testId: "ai", onImport: (items) => void got.push(...items) }));
    const input = m.el.querySelector('[data-testid="ai-file"]') as HTMLInputElement;
    Object.defineProperty(input, "files", { value: [new File([JSON.stringify(chart)], "plot.json")], configurable: true });
    await m.act(() => {
      input.dispatchEvent(new Event("change"));
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(notifications.value.some((n) => /is a plot, not a preprocessing script/.test(n.message))).toBe(true);
    expect(got).toEqual([]);
    expect(m.el.querySelector('[data-testid="ai-history"]')).toBeNull();
    m.unmount();
  });

});
