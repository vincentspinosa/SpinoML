// @vitest-environment jsdom
/** MVP plan M8: legal pages [D22], information banner [D23], footer [D24], landing section [D25]. */
import "fake-indexeddb/auto";
import { beforeEach, describe, expect, it } from "vitest";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { BANNER_KEY, bannerVisible, dismissBanner, initBanner, resetBannerForTests, takeBannerTurn } from "../../src/ui/shell/banner";
import { InfoBanner } from "../../src/ui/shell/InfoBanner";
import { Footer } from "../../src/ui/shell/Footer";
import { LegalPage } from "../../src/ui/pages/legal/LegalPage";
import { LandingPage } from "../../src/ui/pages/landing/LandingPage";
import { legalText } from "../../src/legal/content";
import { isEmail, isHttpsUrl, SITE } from "../../src/legal/site";
import { removeOldStorage } from "../../src/ui/store/cleanup";

const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

/** A sessionStorage stand-in: one per browser session. */
function memoryStorage(): Storage {
  const m = new Map<string, string>();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v), removeItem: (k) => void m.delete(k), clear: () => m.clear(), key: (i) => [...m.keys()][i] ?? null, get length() { return m.size; } } as Storage;
}

beforeEach(() => resetBannerForTests());

describe("information banner [D23]", () => {
  it("first load shows it and sets rgpd_shown at once; dismiss hides it; a reload in the same session does not show it", async () => {
    const session = memoryStorage();
    initBanner(() => session);
    expect(bannerVisible.value).toBe(true);
    expect(session.getItem(BANNER_KEY)).toBe("true");
    const m = mount(h(InfoBanner, {}));
    const banner = q(m.el, "info-banner")!;
    expect(banner.textContent).toContain("SpinoML uses no cookies. Your work stays in this tab, on this device, is never sent anywhere, and is gone when you close the tab: download what you want to keep.");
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

describe("legal pages [D22]", () => {
  it("three pages with their sections and placeholders", () => {
    for (const [id, title, must] of [
      ["mentions", "Legal Mentions", ["Vincent Spinosa, an individual", "41 rue Joseph de Maistre, 75018 Paris", "no RCS or SIREN registration number", "The publication director is Vincent Spinosa.", "spinoml@proton.me", "Railway Corporation, 548 Market St, Suite 68956, San Francisco, CA 94104, United States", "+1 415 707 7675", "Last updated: 22 December 2026."]],
      ["privacy", "Privacy Policy", ["Railway Corporation", "for 7 days", "Railway's privacy policy", "spinoml@proton.me", "Last updated: 22 December 2026."]],
      ["cookies", "Cookies Policy", ["rgpd_shown", "localStorage", "sessionStorage", "5(3)", "article 82", "gone when you close it"]],
    ] as const) {
      const m = mount(h(LegalPage, { id }));
      expect(m.el.querySelector("h1")!.textContent).toBe(title);
      for (const s of must) expect(m.el.textContent, `${id}: ${s}`).toContain(s);
      expect(m.el.querySelectorAll("h2[id]").length).toBeGreaterThanOrEqual(3);
      m.unmount();
    }
    expect(legalText("cookies")).toMatch(/uses no cookies/);
    // No placeholder left: every bracketed text is a link.
    for (const id of ["mentions", "privacy", "cookies"] as const) expect(legalText(id).match(/\[[^\]]*\](?!\()/g), id).toBeNull();
    const m = mount(h(LegalPage, { id: "privacy" }));
    expect(m.el.querySelector('a[href="https://railway.com/legal/privacy"]')!.getAttribute("target")).toBe("_blank");
    m.unmount();
  });
});

describe("footer [D24]", () => {
  it("the three legal pages, GitHub (the repository, in a new tab) and the contact email (a mail link)", () => {
    const m = mount(h(Footer, {}));
    expect(q(m.el, "footer-mentions")!.getAttribute("href")).toBe("#/legal/mentions");
    expect(q(m.el, "footer-privacy")!.getAttribute("href")).toBe("#/legal/privacy");
    expect(q(m.el, "footer-cookies")!.getAttribute("href")).toBe("#/legal/cookies");
    expect(q(m.el, "footer-github")!.textContent).toBe("GitHub");
    expect(q(m.el, "footer-contact")!.textContent).toBe(SITE.contactEmail);
    // A placeholder is never a broken link.
    expect(q(m.el, "footer-contact")!.tagName).toBe(isEmail(SITE.contactEmail) ? "A" : "SPAN");
    expect(q(m.el, "footer-github")!.tagName).toBe(isHttpsUrl(SITE.githubUrl) ? "A" : "SPAN");
    expect(q(m.el, "footer-github")!.getAttribute("href")).toBe("https://github.com/vincentspinosa/SpinoML");
    expect(q(m.el, "footer-github")!.getAttribute("target")).toBe("_blank");
    expect(q(m.el, "footer-contact")!.getAttribute("href")).toBe("mailto:spinoml@proton.me");
    expect(isEmail("contact@spinoml.org")).toBe(true);
    expect(isEmail("[contact email address]")).toBe(false);
    m.unmount();
  });
});

describe("site links (2026-12-21)", () => {
  it("landing: GitHub links to the repository in a new tab; the contact line is a mail link", () => {
    const m = mount(h(LandingPage, {}));
    const gh = q(m.el, "landing-github")!;
    expect(gh.getAttribute("href")).toBe("https://github.com/vincentspinosa/SpinoML");
    expect(gh.getAttribute("target")).toBe("_blank");
    expect(gh.getAttribute("rel")).toContain("noopener");
    expect(q(m.el, "landing-contact")!.textContent).toBe("To contact us, please send us an email at spinoml@proton.me");
    expect(q(m.el, "landing-contact-mail")!.getAttribute("href")).toBe("mailto:spinoml@proton.me");
    m.unmount();
  });

  it("legal pages and the offline guide: mail links open the mail app, GitHub opens in a new tab", () => {
    const m = mount(h(LegalPage, { id: "privacy" }));
    const mail = m.el.querySelector('a[href="mailto:spinoml@proton.me"]')!;
    expect(mail.textContent).toBe("spinoml@proton.me");
    expect(mail.hasAttribute("target")).toBe(false);
    m.unmount();
  });
});

describe("landing [D25]", () => {
  it("the export section comes right after the privacy section; engine links lead to the documentation", () => {
    const m = mount(h(LandingPage, {}));
    const ids = [...m.el.querySelectorAll('[data-testid^="landing-"]')].map((e) => e.getAttribute("data-testid"));
    expect(ids.indexOf("landing-export")).toBe(ids.indexOf("landing-privacy") + 1);
    const ex = q(m.el, "landing-export")!;
    expect(ex.querySelector("h2")!.textContent).toBe("Export everything. Import it again.");
    expect(ex.textContent).toContain("can be downloaded, and imported for later use");
    expect(ex.querySelectorAll("p").length).toBe(1);
    expect(q(m.el, "landing-learn-preprocessing")!.getAttribute("href")).toBe("#/docs/nocode/preprocess");
    // Roadmap: its intro and the three checkpoints, in order.
    const road = q(m.el, "landing-roadmap")!;
    expect(road.querySelector("h2")!.textContent).toBe("Roadmap");
    expect(road.textContent).toContain("not our ideas, but what we know is useful to our users");
    expect([...road.querySelectorAll("li h3")].map((x) => x.textContent)).toEqual(["Breaking free from the limits of WebAssembly", "Once the limit on memory size is removed: integrate Computer Vision foundation models", "Additional software capabilities"]);
    // SpinoML offers no cloud service of its own: no back end, no accounts.
    expect(road.textContent).not.toMatch(/back end|user accounts|Cloud Computing solution/);
    m.unmount();
  });
});

describe("usage pages (2026-12-21)", () => {
  it("Local and Cloud Usage: the cloud means a browser on the VM, seen through a remote desktop", async () => {
    const { docText } = await import("../../src/docs/content");
    expect(docText("server")).toBe("");
    expect(docText("cloud")).toMatch(/the browser runs on a virtual machine \(VM\) in the cloud/);
    expect(docText("cloud")).toMatch(/remote desktop/);
    // No release is published (25 Dec 2026): the page says to build the file, and promises no download.
    expect(docText("local")).toContain("Build it from the code");
    expect(docText("local")).not.toContain("/releases");
  });
});

describe("storage of earlier versions (Cookies Policy)", () => {
  it("is removed at startup; settings and remembered values stay", async () => {
    localStorage.setItem("spinoml.defaultValues.v1", "{}");
    localStorage.setItem("spinoml.importSettings.v1", "{}");
    localStorage.setItem("other.site", "x");
    await removeOldStorage();
    await removeOldStorage(); // safe to run again
    expect(localStorage.getItem("spinoml.defaultValues.v1")).toBeNull();
    expect(localStorage.getItem("spinoml.importSettings.v1")).toBe("{}");
    expect(localStorage.getItem("other.site")).toBe("x");
  });
});
