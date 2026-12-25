// @vitest-environment jsdom
/** MVP plan M7 (D18, D21): Documentation content, renderer safety, menu, links and anchors, generated blocks. */
import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { DOC_FILES, docText } from "../../src/docs/content";
import { renderMarkdown } from "../../src/docs/markdown";
import { setValidationSummary, type ValidationSummary } from "../../src/docs/validation";
import { docsMenu } from "../../src/ui/pages/docs/menu";
import { DocsPage } from "../../src/ui/pages/docs/DocsPage";
import { parseHash, route } from "../../src/ui/router";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

function render(hash: string): HTMLElement {
  route.value = parseHash(hash);
  const m = mount(h(DocsPage, {}));
  const el = m.el.cloneNode(true) as HTMLElement;
  m.unmount();
  return el;
}

function mdFiles(dir: string, base = ""): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? mdFiles(path.join(dir, e.name), `${base}${e.name}/`) : e.name.endsWith(".md") ? [`${base}${e.name.slice(0, -3)}`] : []));
}

afterEach(() => setValidationSummary(null));

describe("content [D21]", () => {
  it("every menu entry has an English file, and every English file is in the bundle", () => {
    const en = DOC_FILES.en!;
    for (const m of docsMenu()) {
      expect(en[m.file], m.file).toBeTruthy();
      if (m.topics.length) expect(en[m.topicFile!], m.topicFile).toBeTruthy();
    }
    expect(mdFiles(path.join(root, "src/docs/en")).sort()).toEqual(Object.keys(en).sort());
  });

  it("menu order and titles follow the plan", () => {
    expect(docsMenu().map((m) => m.title)).toEqual(["Get Started", "Import Dataset", "Preprocess Data", "Create Model", "Train Model", "Use a Trained Model", "Visualize Data", "Replacing the need for user accounts", "Local Usage", "Cloud Usage", "Proof of scientific accuracy", "Useful Information"]);
  });

  it("a missing locale falls back to English", () => {
    expect(docText("start", "fr")).toBe(docText("start", "en"));
    expect(docText("nope")).toBe("");
  });

  it("every section renders without unknown blocks; every internal link and anchor resolves", () => {
    const ids = new Map<string, Set<string>>();
    const links: Array<{ from: string; href: string }> = [];
    for (const m of docsMenu()) {
      const pages = [`#/docs/${m.section}`, ...(m.topics.length ? [`#/docs/${m.section}/${m.topics[0]!.topic}`] : [])];
      for (const p of pages) {
        const el = render(p);
        expect(q(el, "docs-not-found"), p).toBeNull();
        expect(el.textContent, p).not.toMatch(/Unknown block/);
        ids.set(p, new Set([...el.querySelectorAll("[id]")].map((x) => x.id)));
        for (const a of el.querySelectorAll(".docs-content a[href^='#/']")) links.push({ from: p, href: a.getAttribute("href")! });
      }
    }
    for (const { from, href } of links) {
      const r = parseHash(href);
      expect(r.notFound, `${href} from ${from}`).toBeUndefined();
      if (r.name === "docs" && r.params.anchor) {
        const page = href.split("#").slice(0, 2).join("#");
        const known = ids.get(page) ?? new Set([...render(page).querySelectorAll("[id]")].map((x) => x.id));
        ids.set(page, known);
        expect(known.has(r.params.anchor), `${href} from ${from}`).toBe(true);
      }
    }
    expect(links.length).toBeGreaterThan(20);
  });

  it("topics: generated reference with parameters (range, dependencies), status and divergences", () => {
    const op = render("#/docs/preprocess/scale_minmax");
    expect(op.querySelector("h1")!.textContent).toBe("Min-max scale");
    expect(q(op, "docs-topic")!.textContent).toMatch(/Learns from the data/);
    expect(op.querySelector(".docs-params")).toBeTruthy();
    const model = render("#/docs/models/random_forest_classifier");
    expect(model.textContent).toMatch(/Differences from the reference/);
    expect(model.textContent).toMatch(/Range \/ choices/);
    const chart = render("#/docs/visualize/histogram");
    expect(chart.textContent).toMatch(/Draws from: a dataset/);
    expect(render("#/docs/models/nope").querySelector('[data-testid="docs-not-found"]')).toBeTruthy();
  });

  it("Train Model has the metric anchors; Proof of scientific accuracy has the table, Useful Information the capacity [D18]", () => {
    const train = render("#/docs/train");
    expect(train.querySelector("#metric-r2")).toBeTruthy();
    expect(render("#/docs/accuracy").textContent).toMatch(/added by the build/);
    setValidationSummary(JSON.parse(fs.readFileSync(path.join(root, "validation/summary.json"), "utf8")) as ValidationSummary);
    const acc = render("#/docs/accuracy");
    expect(q(acc, "docs-accuracy")).toBeTruthy();
    expect(q(acc, "docs-accuracy-algorithms")!.querySelectorAll("tbody tr").length).toBeGreaterThan(20);
    expect(q(acc, "docs-accuracy-charts")!.querySelectorAll("tbody tr").length).toBeGreaterThan(40);
    expect(acc.textContent).toContain("What the tests do not cover");
    expect(q(render("#/docs/info"), "docs-capacity")).toBeTruthy();
    expect(render("#/docs/accounts").textContent).toContain("nothing you create is kept after you close the tab");
    expect(render("#/docs/accounts").textContent).toContain("one ZIP file");
  });

  it("the accuracy section shows the proof of the proof: mutation score, reference versions, engine hash", () => {
    const s = JSON.parse(fs.readFileSync(path.join(root, "validation/summary.json"), "utf8")) as ValidationSummary;
    setValidationSummary({ ...s, proof: { mutation: { killed: 25, total: 25, equivalent: 1, date: "2026-12-21" }, engineSha256: "ab".repeat(32), python: "3.10.12", libraries: { numpy: "2.0.2", torch: null } } });
    const proof = q(render("#/docs/accuracy"), "docs-accuracy-proof")!;
    expect(proof.textContent).toMatch(/25 of 25 deliberate faults/);
    expect(proof.textContent).toMatch(/Python 3\.10\.12, numpy 2\.0\.2\./);
    expect(proof.textContent).toContain("ab".repeat(32));
  });

  it("Get Started: the five steps, the tutorial buttons and the dataset credit", () => {
    const el = render("#/docs/start");
    for (const n of [1, 2, 3, 4, 5]) expect(el.querySelector(`#step-${n}`), `step ${n}`).toBeTruthy();
    expect(q(el, "docs-tutorial-download")).toBeTruthy();
    expect(el.textContent).toMatch(/CC BY 4\.0/);
    expect(el.querySelector(".docs-callout-warning")).toBeTruthy();
    // New-tab links for the walkthrough's pages.
    expect(el.querySelector('a[href="#/data/import"]')!.getAttribute("target")).toBe("_blank");
  });
});

describe("menu", () => {
  it("highlights the current topic, and the search filters titles", async () => {
    route.value = parseHash("#/docs/preprocess/scale_minmax");
    const m = mount(h(DocsPage, {}));
    expect(m.el.querySelector('.docs-menu a[aria-current="page"]')!.textContent).toBe("Min-max scale");
    const box = q(m.el, "docs-search") as HTMLInputElement;
    await m.act(() => {
      box.value = "roc";
      box.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const titles = [...m.el.querySelectorAll(".docs-menu-list a")].map((a) => a.textContent);
    expect(titles.some((x) => /ROC/i.test(x ?? ""))).toBe(true);
    expect(titles).not.toContain("Min-max scale");
    m.unmount();
  });
});

describe("Markdown renderer", () => {
  const html = (src: string) => {
    const m = mount(h("div", {}, renderMarkdown(src)));
    const out = m.el.innerHTML;
    m.unmount();
    return out;
  };
  it("never injects markup; unsafe links stay text", () => {
    const out = html('<script>alert(1)</script> and <b>x</b>\n\n[bad](javascript:alert(1)) [ok](#/docs/train)');
    expect(out).not.toContain("<script");
    expect(out).toContain("&lt;script&gt;");
    expect(out).not.toContain("javascript:");
    expect(out).toContain('href="#/docs/train"');
  });
  it("blocks: headings with ids (explicit and de-duplicated), lists, tables, code, callouts", () => {
    const out = html("## A b\n\n## A b\n\n## X {#custom}\n\n- one\n  - two\n1. first\n\n| h | i |\n|---|---|\n| 1 | **2** |\n\n```\ncode <x>\n```\n\n> [!TIP]\n> hello `c`");
    expect(out).toContain('id="a-b"');
    expect(out).toContain('id="a-b-2"');
    expect(out).toContain('id="custom"');
    expect(out).toMatch(/<ul><li>one<ul><li>two<\/li><\/ul><\/li><\/ul>/);
    expect(out).toContain("<ol>");
    expect(out).toContain("<strong>2</strong>");
    expect(out).toContain("code &lt;x&gt;");
    expect(out).toContain("docs-callout-tip");
  });
});
