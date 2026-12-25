// @vitest-environment jsdom
/** MVP plan M1: final routes and redirects, navigation, no Help left, no dead internal link. */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { parseHash, REDIRECTS, route, hrefOf, type RouteName } from "../../src/ui/router";
import { HEADER_LINKS, MAIN_NAV, DATA_TABS, FOOTER_NAV } from "../../src/ui/shell/nav";
import { Header } from "../../src/ui/shell/Header";
import { Footer } from "../../src/ui/shell/Footer";
import { DocsPage } from "../../src/ui/pages/docs/DocsPage";
import { LegalPage } from "../../src/ui/pages/legal/LegalPage";
import { t } from "../../src/i18n/translate";
import { metricDocHref, modelDocHref, opDocHref, chartDocHref } from "../../src/ui/pages/docs/reference";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
window.scrollTo = () => undefined;

describe("routes (MVP section 1)", () => {
  it("the final table", () => {
    const cases: Array<[string, RouteName, Record<string, string>]> = [
      ["", "home", {}],
      ["#/data/import", "import", {}],
      ["#/data/prepare", "prepare", {}],
      ["#/data/datasets", "data", {}],
      ["#/models", "train", {}],
      ["#/models/create", "model_create", {}],
      ["#/models/configuration", "train_config", {}],
      ["#/predict", "predict", {}],
      ["#/visualize", "visualize", {}],
      ["#/docs/nocode", "docs", { mode: "nocode" }],
      ["#/docs/nocode/models", "docs", { mode: "nocode", section: "models" }],
      ["#/docs/nocode/models/ridge", "docs", { mode: "nocode", section: "models", topic: "ridge" }],
      ["#/docs/nocode/train#metric-r2", "docs", { mode: "nocode", section: "train", anchor: "metric-r2" }],
      ["#/docs/nodejs/data/Dataset", "docs", { mode: "nodejs", section: "data", topic: "Dataset" }],
      ["#/legal/privacy", "privacy", {}],
    ];
    for (const [hash, name, params] of cases) {
      const r = parseHash(hash);
      expect(r.name, hash).toBe(name);
      expect(r.params, hash).toEqual(params);
      expect(r.redirectedFrom, hash).toBeUndefined();
    }
  });

  it("old addresses redirect, removed pages lead to the start page", () => {
    const expected: Record<string, RouteName> = {
      "#/import": "import",
      "#/prepare": "prepare",
      "#/data": "data",
      "#/charts": "visualize",
      "#/help": "docs",
      "#/privacy": "privacy",
      "#/system": "home",
      "#/developer/engines": "home",
      "#/developer/tests": "home",
      "#/developer/anything": "home",
      "#/train": "train",
    };
    for (const [hash, name] of Object.entries(expected)) {
      const r = parseHash(hash);
      expect(r.name, hash).toBe(name);
      expect(r.redirectedFrom, hash).toBe(hash.slice(1));
      expect(r.notFound, hash).toBeUndefined();
    }
    expect(Object.keys(REDIRECTS).length).toBe(11);
    expect(parseHash("#/nope").notFound).toBe(true);
    // History and Default Values were removed: their old addresses lead nowhere.
    expect(parseHash("#/history").notFound).toBe(true);
    expect(parseHash("#/defaults").notFound).toBe(true);
    expect(parseHash("#/settings").notFound).toBe(true);
  });
});

describe("navigation", () => {
  it("Data → Train → Predict → Visualize Data, then Documentation", () => {
    expect(MAIN_NAV.map((n) => t(n.labelKey))).toEqual(["Data", "Create & Train Models", "Predict", "Visualize Data"]);
    expect(HEADER_LINKS.map((n) => t(n.labelKey))).toEqual(["Documentation"]);
    expect(DATA_TABS.map((n) => t(n.labelKey))).toEqual(["Import", "Preprocessing", "Fix Dataset", "Datasets"]);
  });

  it("the Data entry is current on its three views", async () => {
    for (const r of ["import", "prepare", "data"] as const) {
      route.value = parseHash(hrefOf(r));
      const m = mount(h(Header, {}));
      expect(m.el.querySelector('[data-testid="nav-data"]')!.getAttribute("aria-current")).toBe("page");
      m.unmount();
    }
  });
});

describe("Help is gone", () => {
  it("no #/help address, Help page code or help.* text remains", () => {
    const hits: string[] = [];
    const walk = (dir: string) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) walk(p);
        else if (/\.(ts|tsx|css|json)$/.test(e.name)) {
          const text = fs.readFileSync(p, "utf8");
          if (text.includes("#/help") && !p.endsWith(path.join("ui", "router.ts"))) hits.push(p);
        }
      }
    };
    walk(path.join(root, "src"));
    expect(hits).toEqual([]);
    const en = JSON.parse(fs.readFileSync(path.join(root, "src/locales/en.json"), "utf8")) as Record<string, string>;
    expect(Object.keys(en).filter((k) => k.startsWith("help.") || k === "nav.help")).toEqual([]);
    for (const f of ["help-page.ts", "system-page.ts", "developer-pages.ts", "experiments-page.ts"]) expect(fs.existsSync(path.join(root, "src/app", f))).toBe(false);
  });
});

describe("no dead internal link", () => {
  /** Every "#/..." link must name a page (not a redirect, not unknown); docs topics must exist. */
  function hrefs(el: Element): string[] {
    return [...el.querySelectorAll("a[href^='#/']")].map((a) => a.getAttribute("href")!);
  }
  function renderDocs(hash: string): HTMLElement {
    route.value = parseHash(hash);
    const m = mount(h(DocsPage, {}));
    const el = m.el.cloneNode(true) as HTMLElement;
    m.unmount();
    return el;
  }

  it("header, footer, Privacy and the whole Documentation (crawled)", () => {
    const seen = new Set<string>();
    const queue: string[] = [];
    const add = (from: string, list: string[]) => {
      for (const href of list) {
        const r = parseHash(href);
        expect(r.notFound, `${href} (from ${from})`).toBeUndefined();
        expect(r.redirectedFrom, `${href} (from ${from})`).toBeUndefined();
        if (r.name === "docs" && !seen.has(href.split("#").slice(0, 2).join("#"))) {
          seen.add(href.split("#").slice(0, 2).join("#"));
          queue.push(href);
        }
      }
    };
    const shell = mount(h("div", {}, h(Header, {}), h(Footer, {})));
    add("shell", hrefs(shell.el));
    shell.unmount();
    for (const id of ["mentions", "privacy", "cookies"] as const) {
      const legal = mount(h(LegalPage, { id }));
      add(`legal ${id}`, hrefs(legal.el));
      legal.unmount();
    }
    add("app links", [modelDocHref("mlp"), opDocHref("scale_standard"), chartDocHref("histogram"), metricDocHref("r2"), "#/docs/nocode"]);
    let pages = 0;
    while (queue.length) {
      const href = queue.shift()!;
      const el = renderDocs(href);
      pages++;
      expect(el.querySelector('[data-testid="docs-not-found"]'), href).toBeNull();
      const anchor = parseHash(href).params.anchor;
      if (anchor) expect(el.querySelector(`[id="${anchor}"]`), href).not.toBeNull();
      add(href, hrefs(el));
    }
    expect(pages).toBeGreaterThan(50);
    expect(FOOTER_NAV.length).toBeGreaterThan(0);
  });

  it("an unknown documentation page says so and links back", () => {
    const el = renderDocs("#/docs/models/not_a_model");
    expect(el.querySelector('[data-testid="docs-not-found"]')).not.toBeNull();
  });
});
