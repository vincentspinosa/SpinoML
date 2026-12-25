// @vitest-environment jsdom
/** Small screens: the brand stays; every other header element sits behind the menu button (three lines ↔ X). */
import "fake-indexeddb/auto";
import { describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { Header } from "../../src/ui/shell/Header";

const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

describe("header menu", () => {
  it("the button opens and closes the menu, its icon and label follow; a link closes it", async () => {
    const m = mount(h(Header, {}));
    const btn = q(m.el, "menu-toggle")!;
    const menu = q(m.el, "site-menu")!;
    expect(q(m.el, "brand-home")!.getAttribute("href")).toBe("#/");
    expect(menu.contains(q(m.el, "brand-home"))).toBe(false);
    expect(btn.getAttribute("aria-expanded")).toBe("false");
    expect(menu.getAttribute("data-open")).toBe("false");
    expect(btn.getAttribute("aria-label")).toBe("Open the menu");
    const lines = btn.querySelector("path")!.getAttribute("d");
    await m.act(() => btn.click());
    expect(btn.getAttribute("aria-expanded")).toBe("true");
    expect(menu.getAttribute("data-open")).toBe("true");
    expect(btn.getAttribute("aria-label")).toBe("Close the menu");
    expect(btn.querySelector("path")!.getAttribute("d")).not.toBe(lines);
    await m.act(() => btn.click());
    expect(menu.getAttribute("data-open")).toBe("false");
    expect(btn.querySelector("path")!.getAttribute("d")).toBe(lines);
    await m.act(() => btn.click());
    await m.act(() => void (menu.querySelector("nav a") as HTMLAnchorElement).dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true })));
    expect(menu.getAttribute("data-open")).toBe("false");
    m.unmount();
  });
});
