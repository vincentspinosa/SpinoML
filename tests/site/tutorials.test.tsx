// @vitest-environment jsdom
/** The Tutorials page: its list, and for each tutorial the code and the results it shows, and its links. */
import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { docsTree } from "../../website/docs/reference/tree";
import { TUTORIALS, wholeScript } from "../../website/tutorials/tutorials";
import { resolveNode } from "../../website/pages/docs/NodeDocs";
import { TutorialPage } from "../../website/pages/tutorial/TutorialPage";
import { parseHash, route } from "../../website/router";

const folder = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../examples/tutorials");
function render(hash: string): HTMLElement {
  route.value = parseHash(hash);
  const m = mount(h(TutorialPage, {}));
  const el = m.el.cloneNode(true) as HTMLElement;
  m.unmount();
  return el;
}
afterEach(() => {
  route.value = parseHash("");
});

describe("tutorials", () => {
  it("the list has every tutorial of examples/tutorials", () => {
    expect(TUTORIALS.map((t) => t.id).sort()).toEqual(fs.readdirSync(folder, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort());
    const el = render("#/tutorials");
    for (const t of TUTORIALS) expect(el.querySelector(`[data-testid="tutorial-item-${t.id}"] h2 a`)!.getAttribute("href")).toBe(`#/tutorials/${t.id}`);
    expect(render("#/tutorials/nope").querySelector(".status-warn")).not.toBeNull();
  });

  for (const t of TUTORIALS)
    it(`${t.id}: every part of the script and every result is shown, once, in order; links lead somewhere`, () => {
      const el = render(`#/tutorials/${t.id}`);
      expect(el.textContent).not.toMatch(/Unknown block/);
      expect(el.querySelector(".docs-img-missing")).toBeNull();
      const parts = [...t.script.matchAll(/^\/\/ #region (.+)$/gm)].map((m) => m[1]!);
      expect([...t.text.matchAll(/^\{\{code (.+)\}\}$/gm)].map((m) => m[1])).toEqual(parts);
      expect(new Set([...t.text.matchAll(/^\{\{output (.+)\}\}$/gm)].map((m) => m[1]))).toEqual(new Set(Object.keys(t.output)));
      expect([...t.text.matchAll(/^\{\{file (.+)\}\}$/gm)].map((m) => m[1]).sort()).toEqual(Object.keys(t.files ?? {}).sort());
      for (const [name, text] of Object.entries(t.files ?? {})) if (!name.endsWith(".json")) expect(Math.max(...text.split("\n").map((l) => l.length)), name).toBeLessThanOrEqual(90);
      for (const name of Object.keys(t.images)) expect(t.text, name).toContain(`](img:${name})`);
      const script = wholeScript(t);
      expect(script).not.toContain("#region");
      if (script) expect(el.querySelector('[data-testid="tutorial-script"]')!.textContent).toBe(script);
      expect(Math.max(...script.split("\n").map((l) => l.length)), "a line the page would cut").toBeLessThanOrEqual(90);
      for (const id of ["result", "before", ...(t.dataset ? ["dataset"] : []), "check", "script", "further"]) expect(el.querySelector(`#${id}`), id).not.toBeNull();
      for (const a of el.querySelectorAll(".docs-content a[href^='#/docs']")) {
        const r = parseHash(a.getAttribute("href")!);
        expect(resolveNode(docsTree(), [r.params.section, r.params.topic, r.params.view].filter((x): x is string => !!x)), a.getAttribute("href")!).not.toBeNull();
      }
      for (const a of el.querySelectorAll(".docs-content p a[href^='#/tutorials/'], .docs-content li a[href^='#/tutorials/']")) expect(TUTORIALS.map((x) => x.id), a.getAttribute("href")!).toContain(parseHash(a.getAttribute("href")!).params.id);
    });
});
