// @vitest-environment jsdom
/**
 * Nothing is kept after the tab closes: downloads with names that say what each file is, the close
 * warning while something is not downloaded, the permanent line; and remembered values (the last
 * configuration used) with Reset to default and the "modified" mark.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { addRecord, notDownloaded, resetSessionForTests } from "../../src/registry/store";
import { fileName, latestOf, markLatestDownloaded, recordArchive } from "../../src/ui/download-record";
import { recognizeFile } from "../../src/archive/recognize";
import { installCloseWarning, KeepNotice } from "../../src/ui/shell/KeepNotice";
import { ResetToDefault } from "../../src/ui/components/ResetToDefault";
import * as rv from "../../src/remembered/store";

const source = { page: "prepare", datasetName: "housing.csv", datasetFingerprint: null };
const script = { format: "spinoml-script", formatVersion: "2.1.0", name: "S", steps: [], output: { mode: "single" } };
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

beforeEach(async () => {
  await resetSessionForTests();
  rv.resetRememberedForTests();
});

describe("file names", () => {
  it("spinoml_<type>_<subject>_<detail>_<date-time>, with safe characters only", () => {
    const at = new Date(2026, 11, 22, 14, 30);
    expect(fileName({ type: "dataset", subject: "housing.csv", detail: "v2", ext: "csv", at })).toBe("spinoml_dataset_housing_v2_20261222-1430.csv");
    expect(fileName({ type: "trained-model", subject: "Prix des maisons.csv", detail: "random_forest", ext: ".json", at })).toBe("spinoml_trained-model_Prix-des-maisons_random-forest_20261222-1430.json");
    expect(fileName({ type: "plot", detail: "ROC / curve: #1", ext: "png", at })).toBe("spinoml_plot_ROC-curve-1_20261222-1430.png");
    expect(fileName({ type: "script", subject: null, detail: null, ext: "json", at })).toBe("spinoml_script_20261222-1430.json");
  });
});

describe("downloads and the close warning", () => {
  it("created elements are not downloaded until their Download; imported ones count as kept", async () => {
    await addRecord({ type: "dataset", source, title: "housing.csv", origin: "import", slots: { dataset: { x: 1 } }, how: "import" });
    const s = await addRecord({ type: "script", source, title: "S", slots: { script }, how: "manual" });
    expect(notDownloaded.value.map((r) => r.id)).toEqual([s.id]);
    expect(latestOf("script")!.id).toBe(s.id);
    markLatestDownloaded("script");
    expect(notDownloaded.value).toEqual([]);
  });

  it("an element's ZIP holds it and what it references, and is recognized again", async () => {
    const s = await addRecord({ type: "script", source, title: "S", slots: { script }, how: "manual" });
    const run = await addRecord({ type: "scriptRun", source, title: "S on housing.csv", slots: { summary: {} }, refs: { script: [s.id] }, how: "auto" });
    const r = await recognizeFile("x.zip", await recordArchive(run));
    expect(r.kind).toBe("archive");
    if (r.kind === "archive") expect(r.contents.elements.map((e) => e.type).sort()).toEqual(["script", "scriptRun"]);
  });

  it("closing the tab asks first only while something is not downloaded; the line says how many", async () => {
    const remove = installCloseWarning(window);
    const fire = () => {
      const e = new Event("beforeunload", { cancelable: true }) as BeforeUnloadEvent;
      window.dispatchEvent(e);
      return e.defaultPrevented;
    };
    expect(fire()).toBe(false);
    const m = mount(h(KeepNotice, {}));
    expect(q(m.el, "keep-notice")!.textContent).toContain("please download anything you might need again");
    expect(q(m.el, "keep-pending")).toBeNull();
    await m.act(async () => {
      await addRecord({ type: "script", source, title: "S", slots: { script }, how: "manual" });
    });
    expect(fire()).toBe(true);
    expect(q(m.el, "keep-pending")!.textContent).toBe("1 item(s) not downloaded yet.");
    await m.act(() => markLatestDownloaded("script"));
    expect(fire()).toBe(false);
    expect(q(m.el, "keep-pending")).toBeNull();
    m.unmount();
    remove();
  });
});

describe("remembered values", () => {
  it("the last configuration used is remembered; Reset to default forgets it and puts the software's values back", async () => {
    let applied: Record<string, unknown> | null = null;
    const props = { defaultsKey: "plot:histogram", software: { binCount: 10 }, onApply: (v: Record<string, unknown>) => (applied = v), testId: "rd" };
    const m = mount(h(ResetToDefault, { ...props, form: { binCount: 10 } }));
    // Always shown: "default" while nothing differs, the button disabled.
    expect(q(m.el, "rd-state")!.textContent).toBe("default");
    expect((q(m.el, "rd-reset") as HTMLButtonElement).disabled).toBe(true);
    m.unmount();
    rv.recordUse("plot:histogram", { binCount: 7 });
    const n = mount(h(ResetToDefault, { ...props, form: { binCount: 7 } }));
    expect(q(n.el, "rd-state")!.textContent).toBe("modified");
    expect((q(n.el, "rd-reset") as HTMLButtonElement).disabled).toBe(false);
    await n.act(() => q(n.el, "rd-reset")!.click());
    expect(applied).toEqual({ binCount: 10 });
    expect(rv.rememberedValues.value).toEqual({});
    n.unmount();
  });

  it("a damaged stored value is ignored", async () => {
    const store = { mode: "localstorage" as const, get: async () => "{not json", set: async () => undefined, remove: async () => undefined };
    await rv.loadRememberedValues(store);
    expect(rv.rememberedValues.value).toEqual({});
    const ok = { ...store, get: async () => JSON.stringify({ "plot:histogram": { binCount: 3 }, "bad key": { x: 1 } }) };
    await rv.loadRememberedValues(ok);
    expect(rv.rememberedValues.value).toEqual({ "plot:histogram": { binCount: 3 } });
  });
});

describe("element ZIP names", () => {
  it("say the type, the dataset and what distinguishes the element, once each", async () => {
    const rec = await addRecord({ type: "trainingConfig", source: { ...source, datasetName: "line.csv" }, title: "Training config — line.csv · y", slots: { config: {} }, how: "manual" });
    const names: string[] = [];
    const orig = URL.createObjectURL;
    URL.createObjectURL = () => "blob:x";
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      names.push(this.download);
    };
    const { downloadRecord } = await import("../../src/ui/download-record");
    await downloadRecord(rec);
    URL.createObjectURL = orig;
    HTMLAnchorElement.prototype.click = click;
    expect(names[0]).toMatch(/^spinoml_training-config_line_y_\d{8}-\d{4}\.zip$/);
    expect(notDownloaded.value).toEqual([]);
  });
});

describe("Fix Dataset script", () => {
  it("is remembered like the other elements; its default is an empty script", async () => {
    const fx = await import("../../src/ui/pages/fix/state");
    const step = { op: "separator", separator: ";" } as never;
    rv.recordUse(rv.FIX_DEFAULT_KEY, { steps: [step] });
    fx.resetFix();
    fx.startFromRemembered();
    expect(fx.fixSteps.value).toEqual([step]);
    fx.applyFixDefault(fx.SOFTWARE_FIX_DEFAULT);
    expect(fx.fixSteps.value).toEqual([]);
  });
});

describe("several files at once", () => {
  it("asks each time: one ZIP, one by one, or nothing when closed", async () => {
    const { downloadFiles, pendingBundle } = await import("../../src/ui/download");
    const { DownloadChoice } = await import("../../src/ui/shell/DownloadChoice");
    const got: string[] = [];
    const prevCreate = URL.createObjectURL;
    const prevClick = HTMLAnchorElement.prototype.click;
    URL.createObjectURL = (() => "blob:x") as typeof URL.createObjectURL;
    URL.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      got.push(this.download);
    };
    try {
      const files = [
        { name: "a.csv", data: "x\n1\n", mime: "text/csv" },
        { name: "b.csv", data: "x\n2\n", mime: "text/csv" },
      ];
      // one file: no question
      expect(await downloadFiles(files.slice(0, 1), "one")).toEqual(["a.csv"]);
      expect(pendingBundle.value).toBeNull();
      const m = mount(h(DownloadChoice, {}));
      const q = (id: string) => m.el.querySelector(`[data-testid="${id}"]`) as HTMLButtonElement;
      let p = downloadFiles(files, "pair");
      await m.act(() => undefined);
      expect(q("download-choice").textContent).toContain("Download 2 files");
      await m.act(() => q("download-choice-zip").click());
      expect(await p).toEqual(["pair.zip"]);
      p = downloadFiles(files, "pair");
      await m.act(() => undefined);
      await m.act(() => q("download-choice-separate").click());
      expect(await p).toEqual(["a.csv", "b.csv"]);
      p = downloadFiles(files, "pair");
      await m.act(() => undefined);
      await m.act(() => pendingBundle.value!.answer(null));
      expect(await p).toEqual([]);
      expect(q("download-choice")).toBeNull();
      expect(got).toEqual(["a.csv", "pair.zip", "a.csv", "b.csv"]);
      m.unmount();
    } finally {
      URL.createObjectURL = prevCreate;
      HTMLAnchorElement.prototype.click = prevClick;
    }
  });
});

describe("Train a Model uploads", () => {
  it("Upload Model JSON takes only a model JSON; Upload Training Configuration only a training configuration", async () => {
    const { onlyFormats } = await import("../../src/ui/components/ArtifactImport/ArtifactImport");
    const enc = (v: unknown) => new TextEncoder().encode(JSON.stringify(v));
    const MODEL = ["spinoml-model-config", "spinoml-model", "spinoml-training-checkpoint"] as const;
    const wrong = "This file is not a SpinoML model.";
    expect(onlyFormats(enc({ format: "spinoml-model-config", formatVersion: "1" }), MODEL, wrong)[0]!.format).toBe("spinoml-model-config");
    expect(onlyFormats(enc({ format: "spinoml-model", formatVersion: "2" }), MODEL, wrong)[0]!.format).toBe("spinoml-model");
    for (const bad of [enc({ format: "spinoml-training-config" }), enc({ format: "spinoml-metrics-report" }), enc({ hello: 1 }), new TextEncoder().encode("not json"), new Uint8Array([0x50, 0x4b, 3, 4, 0, 0])]) {
      expect(() => onlyFormats(bad, MODEL, wrong)).toThrow(wrong);
    }
    expect(onlyFormats(enc({ format: "spinoml-training-config" }), ["spinoml-training-config"], "x")[0]!.format).toBe("spinoml-training-config");
  });
});
