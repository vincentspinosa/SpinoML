// @vitest-environment jsdom
/** The website's addresses, its pages, the menu of small screens, what it stores, and its internal links. */
import { afterEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { hrefOf, parseHash, pathOf, route, startRouter, type RouteName } from "../../website/router";
import { App } from "../../website/shell/App";
import { Header } from "../../website/shell/Header";
import { TUTORIALS } from "../../website/tutorials/tutorials";

window.scrollTo = () => undefined;
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
const show = (hash: string) => {
  route.value = parseHash(hash);
  return mount(h(App, {}));
};
afterEach(() => {
  route.value = parseHash("");
});

describe("addresses", () => {
  it("each address opens its page, with its parameters", () => {
    const cases: Array<[string, RouteName, Record<string, string>]> = [
      ["", "home", {}],
      ["#", "home", {}],
      ["#/", "home", {}],
      ["#/docs", "docs", {}],
      ["#/docs/", "docs", {}],
      ["#/docs?x=1", "docs", {}],
      ["#/docs/models/Ridge", "docs", { section: "models", topic: "Ridge" }],
      ["#/docs/models/metrics#metric-r2", "docs", { section: "models", topic: "metrics", anchor: "metric-r2" }],
      ["#/docs/data/Dataset/load", "docs", { section: "data", topic: "Dataset", view: "load" }],
      ["#/tutorials", "tutorial", {}],
      ["#/tutorials/house-prices", "tutorial", { id: "house-prices" }],
      ["#/legal/privacy", "privacy", {}],
    ];
    for (const [hash, name, params] of cases) expect(parseHash(hash), hash).toMatchObject({ name, params });
    expect(pathOf("tutorial")).toBe("/tutorials");
    expect(hrefOf("home")).toBe("#/");
  });

  it("an unknown address opens the landing page", () => {
    for (const hash of ["#/nowhere", "#/data/import", "#/predict", "#anything"]) expect(parseHash(hash).name, hash).toBe("home");
    const m = show("#/nowhere");
    expect(q(m.el, "landing-hero")).not.toBeNull();
    m.unmount();
  });

  it("an anchor inside a page does not change the page", () => {
    const stop = startRouter(window);
    window.location.hash = "#/tutorials";
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    expect(route.value.name).toBe("tutorial");
    window.location.hash = "#step-2";
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    expect(route.value.name).toBe("tutorial");
    stop();
  });
});

describe("pages", () => {
  it("every internal link names a page that exists, and the anchor it points to", () => {
    const queue = ["#/", "#/tutorials", ...TUTORIALS.map((t) => `#/tutorials/${t.id}`), "#/legal/mentions", "#/legal/privacy", "#/legal/cookies"];
    // The links between the pages of the Documentation are followed by docs.test.tsx.
    const seen = new Set(queue);
    for (let href = queue.shift(); href; href = queue.shift()) {
      const r = parseHash(href);
      expect(r.name === "home" && href !== "#/", `${href}: unknown page`).toBe(false);
      const m = show(href);
      expect(q(m.el, "docs-not-found"), href).toBeNull();
      if (r.params.anchor) expect(m.el.querySelector(`[id="${r.params.anchor}"]`), href).not.toBeNull();
      if (r.name !== "docs") {
        for (const a of m.el.querySelectorAll("a[href^='#/']")) {
          const next = a.getAttribute("href")!;
          if (!seen.has(next)) queue.push(next);
          seen.add(next);
        }
      }
      m.unmount();
    }
    expect(seen.size).toBeGreaterThan(30);
  });

  it("an unknown page of the Documentation says so, and links back", () => {
    const m = show("#/docs/models/not_a_model");
    expect(q(m.el, "docs-not-found")).not.toBeNull();
    m.unmount();
  });
});

describe("the menu of small screens", () => {
  it("the button opens and closes the menu, its icon and label follow; a link closes it", async () => {
    const m = mount(h(Header, {}));
    const btn = q(m.el, "menu-toggle")!;
    const menu = q(m.el, "site-menu")!;
    expect(menu.contains(q(m.el, "brand-home"))).toBe(false);
    expect([btn.getAttribute("aria-expanded"), btn.getAttribute("aria-label"), menu.getAttribute("data-open")]).toEqual(["false", "Open the menu", "false"]);
    const lines = btn.querySelector("path")!.getAttribute("d");
    await m.act(() => btn.click());
    expect([btn.getAttribute("aria-expanded"), btn.getAttribute("aria-label"), menu.getAttribute("data-open")]).toEqual(["true", "Close the menu", "true"]);
    expect(btn.querySelector("path")!.getAttribute("d")).not.toBe(lines);
    await m.act(() => void (menu.querySelector("nav a") as HTMLAnchorElement).dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true })));
    expect(menu.getAttribute("data-open")).toBe("false");
    m.unmount();
  });
});
