// @vitest-environment jsdom
/**
 * SDK Implementation, Step 14: the Documentation's two views. Routes and redirects (A), the NodeJS
 * tree and its views (B), the switch button and the search (C), and the rules of every view (D):
 * each starts with its import, has an example, documents every parameter, and keeps its
 * show/hide blocks closed with their summary visible. Every internal link of both views resolves.
 */
import "fake-indexeddb/auto";
import { afterEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { parseHash, route, startRouter } from "../../src/ui/router";
import { DocsPage } from "../../src/ui/pages/docs/DocsPage";
import { docHref, nodeDocHref } from "../../src/ui/pages/docs/reference";
import { nodeTree } from "../../src/docs/nodejs/tree";
import { walk, type ApiItem } from "../../src/docs/nodejs/model";
import { API } from "../../src/docs/nodejs/generated";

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
});

describe("Step 14 A: routes", () => {
  it("#/docs is the No-Code view at #/docs/nocode; both views have their own addresses", () => {
    const r = parseHash("#/docs");
    expect([r.name, r.path, r.params.mode, r.redirectedFrom]).toEqual(["docs", "/docs/nocode", "nocode", "/docs"]);
    expect(parseHash("#/docs/nocode/models/ridge").params).toEqual({ mode: "nocode", section: "models", topic: "ridge" });
    expect(parseHash("#/docs/nodejs").params).toEqual({ mode: "nodejs" });
    expect(parseHash("#/docs/nodejs/data/Dataset/load").params).toEqual({ mode: "nodejs", section: "data", topic: "Dataset", view: "load" });
    for (const hash of ["#/docs/nocode", "#/docs/nodejs/data", "#/docs/nodejs/models/Model/train"]) expect(parseHash(hash).redirectedFrom, hash).toBeUndefined();
  });

  it("the old addresses lead to the No-Code view, anchors kept, and the address bar is rewritten", () => {
    expect(parseHash("#/docs/preprocess/scale_standard").path).toBe("/docs/nocode/preprocess/scale_standard");
    expect(parseHash("#/docs/train#metric-r2").params).toEqual({ mode: "nocode", section: "train", anchor: "metric-r2" });
    expect(parseHash("#/docs/offline").path).toBe("/docs/nocode/local");
    expect(parseHash("#/help").path).toBe("/docs/nocode");
    const replaced: string[] = [];
    const listeners: Array<() => void> = [];
    const win = { location: { hash: "#/docs/train#metric-r2" }, history: { replaceState: (_s: unknown, _t: string, url: string) => replaced.push(url) }, addEventListener: (_e: string, f: () => void) => listeners.push(f), removeEventListener: () => {}, scrollTo: () => {} } as unknown as Window;
    const stop = startRouter(win);
    expect(replaced).toEqual(["#/docs/nocode/train#metric-r2"]);
    stop();
  });

  it("docHref and nodeDocHref", () => {
    expect(docHref("models", "ridge")).toBe("#/docs/nocode/models/ridge");
    expect(docHref("train", undefined, "metric-r2")).toBe("#/docs/nocode/train#metric-r2");
    expect(nodeDocHref()).toBe("#/docs/nodejs");
    expect(nodeDocHref("data/Dataset/load", "parameters")).toBe("#/docs/nodejs/data/Dataset/load#parameters");
  });

  it("an unknown NodeJS page shows the NodeJS start page with the not-found notice", () => {
    const el = render("#/docs/nodejs/nope");
    expect(q(el, "docs-not-found")).not.toBeNull();
    expect(q(el, "docs-not-found")!.querySelector("a")!.getAttribute("href")).toBe("#/docs/nodejs/start");
    expect(el.querySelector("h1")!.textContent).toBe("Get Started");
    expect(q(el, "docs-node-start")!.textContent).toContain("npm install spinoml");
  });
});

describe("Step 14 B: the NodeJS tree", () => {
  const tree = nodeTree();

  it("menu order: Get Started, Installation & Requirements, the modules, the command line, accuracy, Useful Information", () => {
    expect(tree.map((n) => n.title)).toEqual(["Get Started", "Installation & Requirements", "spinoml", "spinoml/data", "spinoml/preprocessing", "spinoml/models", "spinoml/charts", "Command line", "Proof of scientific accuracy", "Useful Information"]);
    const titles = walk(tree).map((x) => x.node.title);
    for (const gone of ["Replacing the need for user accounts", "Local Usage", "Cloud Usage"]) expect(titles).not.toContain(gone);
  });

  it("Get Started starts with npm install spinoml; Installation & Requirements comes second", () => {
    const start = render("#/docs/nodejs");
    const first = start.querySelector(".docs-content pre code")!;
    expect(first.textContent).toBe("npm install spinoml");
    const install = render("#/docs/nodejs/install");
    expect(install.querySelector(".docs-content pre code")!.textContent).toBe("npm install spinoml");
    expect(install.textContent).toContain("Node.js 22 or later");
  });

  it("the tree follows the imports: a view per preprocessing function, in its sub-module", () => {
    const pre = tree.find((n) => n.id === "preprocessing")!;
    for (const c of API.categories) {
      for (const op of c.ops) {
        const path = c.subpath ? ["preprocessing", c.id, op.fn] : ["preprocessing", op.fn];
        const at = walk(tree).find((x) => x.path.join("/") === path.join("/"));
        expect(at, path.join("/")).toBeTruthy();
        expect(at!.node.page().importCode).toBe(`import { ${op.fn} } from "spinoml/preprocessing${c.subpath ? `/${c.id}` : ""}";`);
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
      expect(inst.properties!.find((p) => p.name === "train")!.href).toBe("#/docs/nodejs/models/Model/train");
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
    for (const f of ["load", "loadMany", "fromText", "tutorial"]) expect(dataset.children!.some((n) => n.id === f), f).toBe(true);
    for (const cls of ["TrainingRun", "TrainingResult", "TrainedModel", "PredictionRun", "SearchRun"]) {
      const node = tree.find((n) => n.id === "models")!.children!.find((n) => n.id === cls)!;
      expect(node.children![0]!.title, cls).toBe("Instantiate");
    }
  });

  it("the chart kinds are blocks inside Chart › Instantiate, not views", () => {
    const chart = tree.find((n) => n.id === "charts")!.children!.find((n) => n.id === "Chart")!;
    const kinds = chart.children!.find((n) => n.id === "instantiate")!.page().blocks![0]!.items;
    expect(kinds.length).toBe(52);
    expect(kinds.every((k) => k.kind === "chart kind" && k.children!.length >= 2)).toBe(true);
    expect(chart.children!.map((n) => n.id)).toEqual(["instantiate", "create", "load", "toSvg", "save"]);
  });
});

describe("Step 14 D: every view's rules", () => {
  const all = walk(nodeTree());

  function everyItem(items: readonly ApiItem[] | undefined, f: (i: ApiItem) => void): void {
    for (const i of items ?? []) {
      f(i);
      everyItem(i.children, f);
    }
  }

  it("every code view starts with its import and has an example with no comments and snake_case variables", () => {
    for (const { node, path } of all) {
      const p = node.page();
      if (p.kind === "page") continue;
      const where = path.join("/");
      const cli = path[0] === "cli";
      expect(p.importCode, where).toMatch(cli ? /^npx spinoml/ : /^import /);
      if (!cli) {
        if (p.kind === "overview" && (node.children?.length ?? 0) > 0 && path.length === 1) expect(p.importCode, where).toMatch(/^import \* as /);
        expect(p.example, where).toBeTruthy();
        expect(p.example!, where).not.toMatch(/(^|\s)\/\/|\/\*/);
        for (const m of p.example!.matchAll(/\bconst (\w+)|\[(\w+), (\w+)\] =/g)) for (const v of m.slice(1).filter(Boolean)) expect(v, `${where}: ${v}`).toMatch(/^[a-z][a-z0-9_]*$/);
        expect(p.example!, where).not.toMatch(/\bconst (ds|df|m|r|res|d|x|y)\b/);
      }
    }
    expect(all.length).toBeGreaterThan(300);
  });

  it("every parameter says required or optional and its type; every item has a summary", () => {
    for (const { node, path } of all) {
      const p = node.page();
      everyItem([...(p.params ?? []), ...(p.properties ?? []), ...(p.blocks ?? []).flatMap((b) => b.items)], (i) => {
        const where = `${path.join("/")} › ${i.name}`;
        expect(i.summary, where).toBeTruthy();
        if (i.kind === "parameter" || i.kind === "argument") expect(typeof i.required, where).toBe("boolean");
        if (i.kind === "parameter" || i.kind === "property" || i.kind === "option") expect(i.type, where).toBeTruthy();
      });
    }
  });

  it("pages render: import first, show/hide blocks closed with their summary visible, names in bold and kinds in italic", () => {
    const el = render("#/docs/nodejs/data/Dataset/instantiate");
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
    const load = render("#/docs/nodejs/data/Dataset/load");
    expect(load.querySelector("h1")!.textContent).toBe("Dataset › load");
    const file = [...load.querySelectorAll("[data-testid='docs-api-item']")].find((x) => x.querySelector("strong")!.textContent === "file")!;
    expect(file.textContent).toContain("file parameter — Required — string");
  });

  it("menus: a section's first item is its Overview", () => {
    const el = render("#/docs/nodejs/data/Dataset/load");
    const section = el.querySelector("[data-testid='docs-menu-node-data/Dataset']")!;
    expect(section.textContent).toBe("Overview");
    const branch = section.closest("details")!;
    expect(branch.querySelector("summary")!.textContent).toBe("Dataset");
    expect((branch as HTMLDetailsElement).open).toBe(true);
    expect(el.querySelector("[data-testid='docs-menu-node-data/Dataset/load']")!.getAttribute("aria-current")).toBe("page");
  });
});

describe("Step 14 C: the switch and the search", () => {
  it("the switch is above the search, with the exact labels, and goes to the other view's root", () => {
    for (const [hash, label, to] of [
      ["#/docs/nocode", "Switch to NodeJS Documentation", "#/docs/nodejs"],
      ["#/docs/nodejs/models", "Switch to No-Code Documentation", "#/docs/nocode"],
    ] as const) {
      route.value = parseHash(hash);
      const m = mount(h(DocsPage, {}));
      const button = q(m.el, "docs-switch")!;
      expect(button.tagName).toBe("BUTTON");
      expect(button.textContent).toBe(label);
      expect(button.getAttribute("aria-label")).toBe(label);
      const menu = m.el.querySelector(".docs-menu")!;
      expect(menu.firstElementChild).toBe(button);
      expect(button.compareDocumentPosition(q(m.el, "docs-search")!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      button.click();
      expect(location.hash).toBe(to);
      m.unmount();
    }
  });

  it("the search covers the current view only", async () => {
    const search = async (hash: string, text: string) => {
      route.value = parseHash(hash);
      const m = mount(h(DocsPage, {}));
      const input = q(m.el, "docs-search") as HTMLInputElement;
      await m.act(() => {
        input.value = text;
        input.dispatchEvent(new Event("input"));
      });
      const links = [...m.el.querySelectorAll(".docs-menu a")].map((a) => a.textContent);
      m.unmount();
      return links;
    };
    expect(await search("#/docs/nodejs", "fixData")).toEqual(["fixData"]);
    expect(await search("#/docs/nocode", "fixData")).toEqual([]);
    expect(await search("#/docs/nocode", "Local Usage")).toEqual(["Local Usage"]);
    expect(await search("#/docs/nodejs", "Local Usage")).toEqual([]);
  });
});

describe("Step 14 D T6: links", () => {
  it("every internal link of the NodeJS view resolves (no redirect), anchors included", async () => {
    const seen = new Set<string>();
    const queue = walk(nodeTree()).map((x) => nodeDocHref(x.path.join("/")));
    let pages = 0;
    while (queue.length) {
      const href = queue.shift()!;
      const page = href.split("#").slice(0, 2).join("#");
      if (seen.has(href)) continue;
      seen.add(href);
      const r = parseHash(href);
      expect(r.notFound, href).toBeUndefined();
      expect(r.redirectedFrom, href).toBeUndefined();
      if (r.name !== "docs") continue;
      const el = render(page);
      pages++;
      // jsdom queues a "toggle" task for each open <details>: let them run, or the DOM is kept.
      await new Promise((done) => setTimeout(done, 0));
      expect(q(el, "docs-not-found"), href).toBeNull();
      if (r.params.anchor) expect(el.querySelector(`[id="${r.params.anchor}"]`), href).not.toBeNull();
      for (const a of el.querySelectorAll(".docs-content a[href^='#/']")) {
        const next = a.getAttribute("href")!;
        if (next.startsWith("#/docs/nodejs") && !seen.has(next)) queue.push(next);
        else {
          const nr = parseHash(next);
          expect(nr.notFound, `${next} from ${href}`).toBeUndefined();
          expect(nr.redirectedFrom, `${next} from ${href}`).toBeUndefined();
        }
      }
    }
    expect(pages).toBeGreaterThan(300);
  }, 120_000);
});
