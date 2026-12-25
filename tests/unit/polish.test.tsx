// @vitest-environment jsdom
/** UI plan U13: shortcuts with the focus safeguard, theme and text size, engine Retry, jobs panel, search. */
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { signal } from "@preact/signals";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { createDataset } from "../../src/dataset/canonical";
import type { ColumnData } from "../../src/dataset/types";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { route } from "../../src/ui/router";
import { applyAppearance } from "../../src/ui/store/display";
import * as sb from "../../src/ui/pages/prepare/state";
import { handleShortcut, isTextEditing } from "../../src/ui/shell/shortcuts";
import { EngineGate } from "../../src/ui/shell/EngineGate";
import { setEngineStarter } from "../../src/ui/store/engine";
import { JobsPanel } from "../../src/ui/jobs/JobsPanel";
import { jobs, type Job, type JobStatus } from "../../src/ui/jobs";
import { parsePaletteCss } from "../../src/styles/palette";
import { searchableParams } from "../../src/search/experiment-search";
import { getAlgorithm } from "../../src/models/registry";
import "../../src/models/specs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const wasmBytes = fs.readFileSync(path.join(root, "build/spinoml-engine.wasm"));
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const key = (k: string, extra: Partial<KeyboardEventInit> = {}) => new KeyboardEvent("keydown", { key: k, ctrlKey: true, ...extra });

beforeAll(async () => {
  const s = await instantiateEngine(wasmBytes);
  if (!s.ok) throw new Error("engine");
  wasm.value = s;
  const ds = await createDataset({ id: "d", rowCount: 4, columns: [f("x", [1, 2, 3, 4]), f("y", [2, 4, 6, 8])] });
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
});
afterEach(() => {
  document.body.innerHTML = "";
  jobs.value = [];
});

describe("keyboard shortcuts (audit 1.4)", () => {
  it("undo / redo act on the script only when the focus is not in a text field", () => {
    route.value = { name: "prepare", params: {} } as never;
    sb.newEmptyScript();
    sb.setInput("d", 1);
    sb.addStep("sample_rows", { columns: [] });
    expect(sb.script.value.steps.length).toBe(1);
    expect(handleShortcut(key("z"))).toBe(true);
    expect(sb.script.value.steps.length).toBe(0);
    expect(handleShortcut(key("z", { shiftKey: true }))).toBe(true);
    expect(sb.script.value.steps.length).toBe(1);
    const input = document.createElement("input");
    document.body.append(input);
    input.focus();
    expect(isTextEditing(document.activeElement)).toBe(true);
    expect(handleShortcut(key("z"))).toBe(false);
    expect(sb.script.value.steps.length).toBe(1);
    const cb = document.createElement("input");
    cb.type = "checkbox";
    expect(isTextEditing(cb)).toBe(false);
  });

  it("Ctrl/Cmd+Enter presses the page's main button only when it is enabled; off in Settings → nothing", () => {
    route.value = { name: "train", params: {} } as never;
    const btn = document.createElement("button");
    btn.dataset.testid = "train-fit";
    let clicks = 0;
    btn.onclick = () => clicks++;
    document.body.append(btn);
    expect(handleShortcut(key("Enter", { ctrlKey: false, metaKey: true }))).toBe(true);
    expect(clicks).toBe(1);
    btn.disabled = true;
    expect(handleShortcut(key("Enter"))).toBe(false);
    btn.disabled = false;
    const ta = document.createElement("textarea");
    document.body.append(ta);
    ta.focus();
    expect(handleShortcut(key("Enter"))).toBe(false);
    ta.blur();
    expect(handleShortcut(key("s"))).toBe(false);
    expect(clicks).toBe(1);
  });

  it("Ctrl/Cmd+S is not a shortcut any more (nothing is saved in the browser)", () => {
    expect(handleShortcut(key("s"))).toBe(false);
  });
});

describe("theme and text size (audit 1.7)", () => {
  it("one theme, dark, on <body>; the chart palette stays light", () => {
    delete document.body.dataset.theme;
    applyAppearance();
    expect(document.body.dataset.theme).toBe("dark");
    const css = fs.readFileSync(path.join(root, "src/styles/palette.css"), "utf8");
    expect(css).toContain('body[data-theme="dark"]');
    const p = parsePaletteCss(css);
    // The light values are the first :root block's, whatever the dark block says.
    const firstRoot = css.slice(css.indexOf(":root"), css.indexOf("}"));
    const dark = css.slice(css.indexOf('body[data-theme="dark"]'));
    for (const name of ["--color-white", "--color-black", "--color-blue"] as const) {
      expect(firstRoot).toContain(`${name}: ${p[name]};`);
      expect(dark).not.toContain(`${name}: ${p[name]};`);
    }
  });
});

describe("engine gate (audit 1.5)", () => {
  it("says why, offers Retry, and the engine starts again", async () => {
    let starts = 0;
    setEngineStarter(async () => {
      starts++;
      wasm.value = await instantiateEngine(wasmBytes);
    });
    wasm.value = { ok: false, causes: ["WebAssembly is disabled"] };
    const m = mount(h(EngineGate, { causes: ["WebAssembly is disabled"] }));
    expect(m.el.querySelector('[data-testid="wasm-why"]')!.textContent).toContain("WebAssembly is disabled");
    await m.act(() => (m.el.querySelector('[data-testid="wasm-retry"]') as HTMLButtonElement).click());
    await new Promise((r) => setTimeout(r, 50));
    expect(starts).toBe(1);
    expect(wasm.value?.ok).toBe(true);
    m.unmount();
  });
});

describe("jobs panel", () => {
  const fake = (id: number, status: JobStatus, endedAgo: number | null): Job =>
    ({ id, kind: "k", label: `job ${id}`, origin: "", startedAt: Date.now() - 5000, endedAt: signal(endedAgo === null ? null : Date.now() - endedAgo), status: signal(status), progress: signal(null), result: Promise.resolve(), cancel: () => undefined }) as unknown as Job;

  it("shows running jobs, at most two recent finished ones (dismissable), and 'paused'", async () => {
    jobs.value = [fake(1, "done", 1000), fake(2, "failed", 900), fake(3, "paused", 800), fake(4, "running", null), fake(5, "done", 60_000)];
    const m = mount(h(JobsPanel, {}));
    const items = () => [...m.el.querySelectorAll('[data-testid="job"]')].map((x) => x.querySelector("strong")!.textContent);
    expect(items()).toEqual(["job 4", "job 2", "job 3"]);
    expect(m.el.textContent).toContain("paused");
    await m.act(() => (m.el.querySelectorAll('[data-testid="job-dismiss"]')[1] as HTMLButtonElement).click());
    expect(items()).toEqual(["job 4", "job 1", "job 2"]);
    m.unmount();
  });
});

describe("search", () => {
  it("never searches parameters that only change the report", () => {
    const names = searchableParams(getAlgorithm("linear_regression")).map((p) => p.name);
    expect(names).not.toContain("inference");
    expect(names).not.toContain("confidenceLevel");
  });
});
