// @vitest-environment jsdom
/**
 * The Documentation: its addresses, its tree and menu, the rules of every page (it starts with its
 * import, has an example, documents every parameter), its texts, its links, and the Markdown renderer.
 */
import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { DOC_FILES, docText } from "../../website/docs/content";
import { renderMarkdown } from "../../website/docs/markdown";
import { setValidationSummary, type ValidationSummary } from "../../website/docs/validation";
import { parseHash, route } from "../../website/router";
import { DocsPage } from "../../website/pages/docs/DocsPage";
import { docHref } from "../../website/pages/docs/reference";
import { docsTree } from "../../website/docs/reference/tree";
import { walk, type ApiItem } from "../../website/docs/reference/model";
import { API, chartKinds } from "../../website/docs/reference/generated";
import { CHART_PICTURES } from "../../website/docs/charts";
import { SKLEARN_EXCEPTIONS, sklearnClass, sklearnName } from "../../website/docs/reference/sklearn";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

function render(hash: string): HTMLElement {
  route.value = parseHash(hash);
  const m = mount(h(DocsPage, {}));
  const el = m.el.cloneNode(true) as HTMLElement;
  m.unmount();
  return el;
}

afterEach(() => {
  route.value = parseHash("");
  setValidationSummary(null);
});

describe("addresses", () => {
  it("one tree at #/docs", () => {
    expect(parseHash("#/docs").params).toEqual({});
    expect(parseHash("#/docs/data").params).toEqual({ section: "data" });
    expect(parseHash("#/docs/data/Dataset/load#parameters").params).toEqual({ section: "data", topic: "Dataset", view: "load", anchor: "parameters" });
    expect(docHref()).toBe("#/docs");
    expect(docHref("data/Dataset/load", "parameters")).toBe("#/docs/data/Dataset/load#parameters");
  });

  it("an unknown page shows Get Started, and says so", () => {
    for (const hash of ["#/docs/nope", "#/docs/a/b/c/d", "#/docs/data/Dataset/nope"]) {
      const el = render(hash);
      expect(q(el, "docs-not-found")!.querySelector("a")!.getAttribute("href"), hash).toBe("#/docs/start");
      expect(el.querySelector("h1")!.textContent, hash).toBe("Get Started");
    }
    expect(q(render("#/docs"), "docs-not-found")).toBeNull();
  });
});

describe("texts", () => {
  const mdFiles = (dir: string, base = ""): string[] =>
    fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? mdFiles(path.join(dir, e.name), `${base}${e.name}/`) : e.name.endsWith(".md") ? [`${base}${e.name.slice(0, -3)}`] : []));

  it("every file is in the bundle and shown by one page", () => {
    const files = mdFiles(path.join(root, "website/docs/en")).sort();
    expect(Object.keys(DOC_FILES.en!).sort()).toEqual(files);
    expect(walk(docsTree()).flatMap((x) => x.node.page().file ?? []).sort()).toEqual(files);
  });

  it("a missing locale falls back to English", () => {
    expect(docText("start", "fr")).toBe(docText("start", "en"));
    expect(docText("nope")).toBe("");
  });

  it("the tables generated in the texts", () => {
    expect(render("#/docs/models/metrics").querySelector("#metric-r2")).toBeTruthy();
    expect(render("#/docs/accuracy").textContent).toMatch(/added by the build/);
    const s = JSON.parse(fs.readFileSync(path.join(root, "validation/summary.json"), "utf8")) as ValidationSummary;
    setValidationSummary({ ...s, proof: { mutation: { killed: 25, total: 25, equivalent: 1, date: "2026-12-21" }, engineSha256: "ab".repeat(32), python: "3.10.12", libraries: { numpy: "2.0.2", torch: null } } } as ValidationSummary);
    const accuracy = render("#/docs/accuracy");
    expect(q(accuracy, "docs-accuracy-algorithms")!.querySelectorAll("tbody tr").length).toBeGreaterThan(10);
    expect(q(accuracy, "docs-accuracy-charts")!.querySelectorAll("tbody tr").length).toBeGreaterThan(20);
    const proof = q(accuracy, "docs-accuracy-proof")!.textContent!;
    expect(proof).toMatch(/25 of 25 deliberate faults/);
    expect(proof).toMatch(/Python 3\.10\.12, numpy 2\.0\.2\./);
    expect(proof).toContain("ab".repeat(32));
    expect(q(render("#/docs/info"), "docs-capacity")).toBeTruthy();
  });

  it("scikit-learn's names: every exception names a parameter that exists", () => {
    const el = render("#/docs/scikit-learn");
    expect(q(el, "docs-sklearn-models")!.querySelectorAll("tbody tr").length).toBe(API.models.filter((m) => sklearnClass(m.id)).length);
    expect(q(el, "docs-sklearn-functions")!.querySelectorAll("tbody tr").length).toBeGreaterThan(30);
    for (const [id, names] of Object.entries(SKLEARN_EXCEPTIONS)) {
      const models = id === "*" ? API.models : API.models.filter((m) => m.id === id);
      expect(models.length, id).toBeGreaterThan(0);
      for (const name of Object.keys(names)) expect(models.some((m) => m.params.some((p) => p.name === name)), `${id}.${name}`).toBe(true);
    }
    expect(sklearnName("logistic_regression", "C")).toBe("`C`");
    expect(sklearnName("random_forest_classifier", "nEstimators")).toBe("`n_estimators`");
    expect(sklearnName("mlp", "epochs")).toBeNull();
  });
});

describe("the tree", () => {
  const tree = docsTree();

  it("menu order", () => {
    expect(tree.map((n) => n.title)).toEqual(["Get Started", "Installation & Requirements", "Integrate SpinoML in an application", "spinoml", "spinoml/data", "spinoml/preprocessing", "spinoml/models", "spinoml/charts", "For scikit-learn users", "Proof of scientific accuracy", "Useful Information"]);
  });

  it("Get Started starts with npm install spinoml", () => {
    for (const hash of ["#/docs", "#/docs/install"]) expect(render(hash).querySelector(".docs-content pre code")!.textContent, hash).toBe("npm install spinoml");
  });

  it("the tree follows the imports: a view per preprocessing function, in its sub-module", () => {
    const pre = tree.find((n) => n.id === "preprocessing")!;
    for (const c of API.categories) {
      for (const op of c.ops) {
        const path = c.subpath ? ["preprocessing", c.id.replace(/_([a-z])/g, (_m, x: string) => x.toUpperCase()), op.fn] : ["preprocessing", op.fn];
        const at = walk(tree).find((x) => x.path.join("/") === path.join("/"));
        expect(at, path.join("/")).toBeTruthy();
        expect(at!.node.page().importCode).toBe(`import { ${op.fn} } from "spinoml/preprocessing${c.subpath ? `/${c.id.replace(/_([a-z])/g, (_m, x: string) => x.toUpperCase())}` : ""}";`);
      }
    }
    expect(walk(pre.children!).filter((x) => !x.node.children).length).toBe(API.categories.reduce((n, c) => n + c.ops.length, 0));
  });

  it("each model class has Overview and Instantiate; the shared methods are Model's, linked", () => {
    const models = tree.find((n) => n.id === "models")!;
    for (const m of API.models) {
      const cls = models.children!.find((n) => n.id === m.cls)!;
      expect(cls.children!.map((n) => n.id), m.cls).toEqual(["instantiate"]);
      const inst = cls.children![0]!.page();
      expect(inst.properties!.find((p) => p.name === "train")!.href).toBe("#/docs/models/Model/train");
      expect(inst.params![0]!.children?.length ?? 0).toBe(m.params.length);
    }
    const model = models.children!.find((n) => n.id === "Model")!;
    expect(model.children!.map((n) => n.id)).toEqual(expect.arrayContaining(["instantiate", "train", "search", "preflight", "saveConfig", "list", "fitting", "fromConfig", "load"]));
  });

  it("classes without a public constructor: Instantiate says how to obtain one, and every factory has its view", () => {
    const data = tree.find((n) => n.id === "data")!;
    const dataset = data.children!.find((n) => n.id === "Dataset")!;
    expect(dataset.children![0]!.id).toBe("instantiate");
    expect(dataset.children![0]!.page().intro).toContain("no public constructor");
    for (const f of ["load", "loadMany", "fromText", "fromBuffer", "fromRows", "tutorial"]) expect(dataset.children!.some((n) => n.id === f), f).toBe(true);
    for (const cls of ["TrainingRun", "TrainingResult", "TrainedModel", "PredictionRun", "SearchRun"]) {
      const node = tree.find((n) => n.id === "models")!.children!.find((n) => n.id === cls)!;
      expect(node.children![0]!.title, cls).toBe("Instantiate");
    }
  });

  it("each chart has its page, in a category, with its picture", () => {
    const charts = tree.find((n) => n.id === "charts")!.children!.filter((n) => n.group);
    expect(charts.length).toBe(8);
    const kinds = charts.flatMap((c) => c.children!);
    expect(kinds.map((k) => k.id).sort()).toEqual(chartKinds().map((k) => k.kind).sort());
    for (const k of kinds) expect(CHART_PICTURES[k.page().image!], k.id).toMatch(/^data:image\/svg\+xml,/);
    const el = render("#/docs/charts/distributions/histogram");
    expect(q(el, "docs-chart")!.getAttribute("alt")).toContain("Histogram");
    expect(q(el, "docs-import")!.textContent).toBe('import { Chart } from "spinoml/charts";');
  });
});

describe("every page's rules", () => {
  const all = walk(docsTree());

  function everyItem(items: readonly ApiItem[] | undefined, f: (i: ApiItem) => void): void {
    for (const i of items ?? []) {
      f(i);
      everyItem(i.children, f);
    }
  }

  it("every code view starts with its import and has an example with no comments and camelCase variables", () => {
    for (const { node, path } of all) {
      const p = node.page();
      if (p.kind === "page" || p.kind === "type") continue;
      const where = path.join("/");
      expect(p.importCode, where).toMatch(/^import /);
      if (p.kind === "overview" && (node.children?.length ?? 0) > 0 && path.length === 1) expect(p.importCode, where).toMatch(/^import \* as /);
      expect(p.example, where).toBeTruthy();
      expect(p.example!, where).not.toMatch(/(^|\s)\/\/|\/\*/);
      for (const m of p.example!.matchAll(/\bconst (\w+)|\[(\w+), (\w+)\] =/g)) for (const v of m.slice(1).filter(Boolean)) expect(v, `${where}: ${v}`).toMatch(/^[a-z][a-zA-Z0-9]*$/);
      expect(p.example!, where).not.toMatch(/\bconst (ds|df|m|r|res|d|x|y)\b/);
    }
    expect(all.length).toBeGreaterThan(250);
  });

  it("every parameter says required or optional and its type; every item has a summary", () => {
    for (const { node, path } of all) {
      const p = node.page();
      everyItem([...(p.params ?? []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)], (i) => {
        const where = `${path.join("/")} › ${i.name}`;
        expect(i.summary, where).toBeTruthy();
        if (i.kind === "parameter") expect(typeof i.required, where).toBe("boolean");
        if (i.kind === "parameter" || i.kind === "property" || i.kind === "option") expect(i.type, where).toBeTruthy();
      });
    }
  });

  /** Every text of the Documentation: the pages, and each entry's line, details and values. */
  function texts(): Array<{ where: string; text: string }> {
    const out: Array<{ where: string; text: string }> = [];
    for (const { node, path } of all) {
      const p = node.page();
      const where = path.join("/");
      out.push({ where, text: node.summary }, { where, text: p.kind === "page" ? docText(p.file!) : p.intro });
      for (const b of p.blocks ?? []) out.push({ where, text: b.intro ?? "" });
      everyItem([...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)], (i) => {
        out.push({ where: `${where} › ${i.name}`, text: [i.summary, i.detail ?? "", ...(i.values ?? []).map((v) => v.doc)].join("\n") });
      });
    }
    return out;
  }
  const withoutCode = (text: string) => text.replace(/```[\s\S]*?```/g, "").replace(/`[^`\n]*`/g, "`");

  it("bold is for the names (parameters, fields, methods…) and italic for their kind and status, nowhere else", () => {
    const names = new Set<string>(["introspection"]);
    for (const { node } of all) {
      const p = node.page();
      if (node.id === node.title) names.add(node.id);
      everyItem([...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)], (i) => i.name.split(/, | \/ /).forEach((n) => names.add(n)));
    }
    const wrong: string[] = [];
    for (const { where, text } of texts()) {
      const plain = withoutCode(text);
      for (const m of plain.matchAll(/\*\*([^*]+)\*\*/g)) if (!names.has(m[1]!)) wrong.push(`${where}: **${m[1]}**`);
      for (const m of plain.replace(/\*\*[^*]+\*\*/g, "").matchAll(/(?<![*\w])\*([^*\s][^*\n]*)\*(?!\*)/g)) wrong.push(`${where}: *${m[1]}*`);
    }
    expect([...new Set(wrong)]).toEqual([]);
  });

  it("the line always visible is short: three lines, and five at most", () => {
    const long: string[] = [];
    for (const { node, path } of all) {
      const p = node.page();
      everyItem([...(p.params ?? []), ...(p.returns ? [p.returns] : []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)], (i) => {
        if (i.summary.length > 240) long.push(`${path.join("/")} › ${i.name}: ${i.summary.length}`);
      });
    }
    expect([...new Set(long)]).toEqual([]);
  });

  it("names lead to their pages by themselves: classes, types, methods, operations and subjects", () => {
    const el = render("#/docs/models/Model/train");
    const links = new Set([...el.querySelectorAll(".docs-content a")].map((a) => a.getAttribute("href")));
    for (const href of ["#/docs/data/Dataset", "#/docs/spinoml/types/TrainOptions", "#/docs/models/evaluation#protocols", "#/docs/spinoml/errors/OptionError"]) expect(links.has(href), href).toBe(true);
    expect([...el.querySelectorAll(".docs-node-intro a, .docs-api a")].some((a) => a.getAttribute("href") === "#/docs/models/Model/train")).toBe(false);
    const model = render("#/docs/models/KMeans");
    expect([...model.querySelectorAll(".docs-node-intro a")].map((a) => a.getAttribute("href"))).toContain("#/docs/models/Model/search");
  });

  it("pages render: import first, show/hide blocks closed with their summary visible, names in bold and kinds in italic", () => {
    const el = render("#/docs/data/Dataset/instantiate");
    const page = q(el, "docs-node-page")!;
    expect(page.firstElementChild!.id).toBe("import");
    expect(page.children[1]!.getAttribute("data-testid")).toBe("docs-import");
    expect(page.children[1]!.textContent).toBe('import { Dataset } from "spinoml/data";');
    const blocks = [...page.querySelectorAll("details.docs-api")];
    expect(blocks.length).toBeGreaterThan(10);
    for (const d of blocks) expect((d as HTMLDetailsElement).open).toBe(false);
    const columns = blocks.find((d) => d.querySelector("summary strong")!.textContent === "columns")!;
    expect(columns.querySelector("summary em")!.textContent).toBe("property");
    expect(columns.querySelector("summary")!.textContent).toContain("contains name, type, role, missing fields");
    const load = render("#/docs/data/Dataset/load");
    expect(load.querySelector("h1")!.textContent).toBe("Dataset › load");
    const file = [...load.querySelectorAll("[data-testid='docs-api-item']")].find((x) => x.querySelector("strong")!.textContent === "file")!;
    expect(file.textContent).toContain("file parameter — Required — string");
  });

  it("menus: a section's first item is its Overview", () => {
    const el = render("#/docs/data/Dataset/load");
    const section = el.querySelector("[data-testid='docs-menu-node-data/Dataset']")!;
    expect(section.textContent).toBe("Overview");
    const branch = section.closest("details")!;
    expect(branch.querySelector("summary")!.textContent).toBe("Dataset");
    expect((branch as HTMLDetailsElement).open).toBe(true);
    expect(el.querySelector("[data-testid='docs-menu-node-data/Dataset/load']")!.getAttribute("aria-current")).toBe("page");
  });
});

describe("menu and links", () => {
  it("the search filters the titles", async () => {
    route.value = parseHash("#/docs");
    const m = mount(h(DocsPage, {}));
    const input = q(m.el, "docs-search") as HTMLInputElement;
    await m.act(() => {
      input.value = "fixData";
      input.dispatchEvent(new Event("input"));
    });
    expect([...m.el.querySelectorAll(".docs-menu a")].map((a) => a.textContent)).toEqual(["fixData"]);
    m.unmount();
  });

  it("every internal link leads to a page that exists, anchors included", async () => {
    const seen = new Set<string>();
    const queue = walk(docsTree()).map((x) => docHref(x.path.join("/")));
    let pages = 0;
    while (queue.length) {
      const href = queue.shift()!;
      const page = href.split("#").slice(0, 2).join("#");
      if (seen.has(href)) continue;
      seen.add(href);
      const r = parseHash(href);
      expect(r.name, href).not.toBe("home");
      if (r.name !== "docs") continue;
      const el = render(page);
      expect(el.textContent, href).not.toMatch(/Unknown block/);
      pages++;
      // jsdom queues a "toggle" task for each open <details>: let them run, or the DOM is kept.
      await new Promise((done) => setTimeout(done, 0));
      expect(q(el, "docs-not-found"), href).toBeNull();
      if (r.params.anchor) expect(el.querySelector(`[id="${r.params.anchor}"]`), href).not.toBeNull();
      for (const a of el.querySelectorAll(".docs-content a[href^='#/']")) {
        const next = a.getAttribute("href")!;
        if (next.startsWith("#/docs") && !seen.has(next)) queue.push(next);
        else {
          expect(parseHash(next).name, `${next} from ${href}`).not.toBe("home");
        }
      }
    }
    expect(pages).toBeGreaterThan(250);
  }, 120_000);
});

describe("Markdown renderer", () => {
  const html = (src: string) => {
    const m = mount(h("div", {}, renderMarkdown(src)));
    const out = m.el.innerHTML;
    m.unmount();
    return out;
  };
  it("never injects markup; unsafe links stay text", () => {
    const out = html('<script>alert(1)</script> and <b>x</b>\n\n[bad](javascript:alert(1)) [ok](#/docs/models)');
    expect(out).not.toContain("<script");
    expect(out).toContain("&lt;script&gt;");
    expect(out).not.toContain("javascript:");
    expect(out).toContain('href="#/docs/models"');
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
