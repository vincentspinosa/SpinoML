// @vitest-environment jsdom
/** Legal pages, information banner, footer. */
import { beforeEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { BANNER_KEY, bannerVisible, dismissBanner, initBanner, resetBannerForTests, takeBannerTurn } from "../../website/shell/banner";
import { InfoBanner } from "../../website/shell/InfoBanner";
import { Footer } from "../../website/shell/Footer";
import { LegalPage } from "../../website/pages/legal/LegalPage";
import { legalText } from "../../website/legal/content";
import { SITE } from "../../website/legal/site";

const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

/** A sessionStorage stand-in: one per browser session. */
function memoryStorage(): Storage {
  const m = new Map<string, string>();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v), removeItem: (k) => void m.delete(k), clear: () => m.clear(), key: (i) => [...m.keys()][i] ?? null, get length() { return m.size; } } as Storage;
}

beforeEach(() => resetBannerForTests());

describe("information banner", () => {
  it("first load shows it and sets rgpd_shown at once; dismiss hides it; a reload in the same session does not show it", async () => {
    const session = memoryStorage();
    initBanner(() => session);
    expect(bannerVisible.value).toBe(true);
    expect(session.getItem(BANNER_KEY)).toBe("true");
    const m = mount(h(InfoBanner, {}));
    const banner = q(m.el, "info-banner")!;
    expect(banner.textContent).toContain("This website uses no cookies, and does not track you.");
    expect(banner.querySelector('a[href="#/legal/cookies"]')!.textContent).toBe("Cookies Policy");
    expect(q(m.el, "info-banner-dismiss")!.getAttribute("aria-label")).toBe("Dismiss");
    expect(document.body.classList.contains("has-info-banner")).toBe(true);
    await m.act(() => q(m.el, "info-banner-dismiss")!.click());
    expect(q(m.el, "info-banner")).toBeNull();
    expect(document.body.classList.contains("has-info-banner")).toBe(false);
    m.unmount();
    resetBannerForTests(); // reload: same sessionStorage
    initBanner(() => session);
    expect(bannerVisible.value).toBe(false);
  });

  it("shown once per session even when not dismissed; a new session shows it again", () => {
    const s1 = memoryStorage();
    expect(takeBannerTurn(() => s1)).toBe(true);
    expect(takeBannerTurn(() => s1)).toBe(false);
    expect(takeBannerTurn(() => memoryStorage())).toBe(true);
  });

  it("blocked sessionStorage: an in-memory flag, at most once per page load", () => {
    const blocked = () => {
      throw new DOMException("denied", "SecurityError");
    };
    expect(takeBannerTurn(blocked)).toBe(true);
    expect(takeBannerTurn(blocked)).toBe(false);
    resetBannerForTests(); // a new page load
    expect(takeBannerTurn(blocked)).toBe(true);
    dismissBanner();
  });
});

describe("legal pages", () => {
  it("three pages with their sections, and no detail left to fill in", () => {
    for (const [id, title, must] of [
      ["mentions", "Legal Mentions", ["Vincent Spinosa, an individual", "41 rue Joseph de Maistre, 75018 Paris", "no RCS or SIREN registration number", "The publication director is Vincent Spinosa.", "spinoml@proton.me", "Railway Corporation, 548 Market St, Suite 68956, San Francisco, CA 94104, United States", "+1 415 707 7675", "Last updated: 28 December 2026."]],
      ["privacy", "Privacy Policy", ["Railway Corporation", "for 7 days", "Railway's privacy policy", "makes no network request", "spinoml@proton.me", "Last updated: 28 December 2026."]],
      ["cookies", "Cookies Policy", ["rgpd_shown", "sessionStorage", "5(3)", "article 82", "deletes it when you close the tab"]],
    ] as const) {
      const m = mount(h(LegalPage, { id }));
      expect(m.el.querySelector("h1")!.textContent).toBe(title);
      for (const s of must) expect(m.el.textContent, `${id}: ${s}`).toContain(s);
      expect(m.el.querySelectorAll("h2[id]").length).toBeGreaterThanOrEqual(3);
      m.unmount();
    }
    expect(legalText("cookies")).toMatch(/uses no cookies/);
    expect(legalText("privacy")).toMatch(/collects no personal data/);
    expect(legalText("privacy")).toMatch(/CNIL/);
    // The Cookies Policy names what the site stores.
    expect([...legalText("cookies").matchAll(/`(\w+)`/g)].map((m) => m[1])).toEqual([BANNER_KEY, "spinoml"]);
    // No placeholder left: every bracketed text is a link.
    for (const id of ["mentions", "privacy", "cookies"] as const) expect(legalText(id).match(/\[[^\]]*\](?!\()/g), id).toBeNull();
    const m = mount(h(LegalPage, { id: "privacy" }));
    expect(m.el.querySelector('a[href="https://railway.com/legal/privacy"]')!.getAttribute("target")).toBe("_blank");
    m.unmount();
  });
});

describe("footer", () => {
  it("the three legal pages, GitHub (the repository, in a new tab) and the contact email (a mail link)", () => {
    const m = mount(h(Footer, {}));
    expect(q(m.el, "footer-mentions")!.getAttribute("href")).toBe("#/legal/mentions");
    expect(q(m.el, "footer-privacy")!.getAttribute("href")).toBe("#/legal/privacy");
    expect(q(m.el, "footer-cookies")!.getAttribute("href")).toBe("#/legal/cookies");
    expect(q(m.el, "footer-github")!.textContent).toBe("GitHub");
    expect(q(m.el, "footer-contact")!.textContent).toBe(SITE.contactEmail);
    expect(q(m.el, "footer-github")!.getAttribute("href")).toBe("https://github.com/vincentspinosa/SpinoML");
    expect(q(m.el, "footer-github")!.getAttribute("target")).toBe("_blank");
    expect(q(m.el, "footer-contact")!.getAttribute("href")).toBe("mailto:spinoml@proton.me");
    m.unmount();
  });
});

describe("site links", () => {
  it("legal pages: mail links open the mail app", () => {
    const m = mount(h(LegalPage, { id: "privacy" }));
    const mail = m.el.querySelector('a[href="mailto:spinoml@proton.me"]')!;
    expect(mail.textContent).toBe("spinoml@proton.me");
    expect(mail.hasAttribute("target")).toBe(false);
    m.unmount();
  });
});
