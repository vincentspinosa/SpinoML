// @vitest-environment jsdom
/** The landing page, the header, the footer's npm link and the built page's data. */
import { describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { Footer } from "../../website/shell/Footer";
import { Header } from "../../website/shell/Header";
import { INSTALL, LandingPage } from "../../website/pages/landing/LandingPage";
import { parseHash, route } from "../../website/router";
import { API, chartKinds } from "../../website/docs/reference/generated";
import { SITE } from "../../website/legal/site";
import en from "../../website/en.json";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = (f: string) => fs.readFileSync(path.join(root, f), "utf8");
const TITLE = "All-in-one ML npm package, with Data preprocessing, Model training & inference, & Visualization.";
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
const link = (el: Element, id: string) => {
  const a = q(el, id)!;
  return [a.tagName, a.getAttribute("href"), a.getAttribute("target")];
};
const page = () => mount(h(LandingPage, {}));

describe("landing page", () => {
  it("hero: the exact title, Documentation, Tutorials, and the install command with its copy button", async () => {
    const m = page();
    expect(q(m.el, "landing-hero")!.querySelector("h1")!.textContent).toBe(TITLE);
    expect(link(m.el, "landing-docs")).toEqual(["A", "#/docs", null]);
    expect(link(m.el, "landing-tutorial")).toEqual(["A", "#/tutorials", null]);
    expect(q(m.el, "landing-install")!.textContent).toBe("npm install spinoml");
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    await m.act(() => q(m.el, "landing-copy")!.click());
    await m.act(() => undefined);
    expect(writeText).toHaveBeenCalledWith(INSTALL);
    expect(q(m.el, "landing-copy")!.textContent).toBe("Copied");
    m.unmount();
  });

  it("every number of the page is the code's", () => {
    // The validation summary lists every metric of the engine (tests/validation keeps it complete).
    const summary = JSON.parse(read("validation/summary.json")) as Record<"algorithms" | "operations" | "metrics" | "charts" | "annex", Array<{ parity: { cases: number } }>>;
    const operations = API.categories.reduce((n, c) => n + c.ops.length, 0);
    // Without the two baselines, which are there to be compared with.
    const models = API.models.filter((m) => !m.id.startsWith("dummy_")).length;
    const counts: Record<string, number> = {
      "types of ML models": models,
      "types of models": models,
      "data operations": operations,
      operations,
      "types of charts": chartKinds().length,
      metrics: summary.metrics.length,
    };
    let seen = 0;
    for (const [key, text] of Object.entries(en).filter(([k]) => k.startsWith("landing."))) {
      for (const m of text.matchAll(/(\d+) (types of ML models|types of models|data operations|operations|types of charts|metrics)/g)) {
        expect(Number(m[1]), `${key}: ${m[0]}`).toBe(counts[m[2]!]);
        seen++;
      }
    }
    expect(seen).toBeGreaterThanOrEqual(7);
    expect(en["landing.tested.body"]).toContain("4,000+ comparisons");
    const { algorithms, operations: steps, metrics, charts, annex } = summary;
    expect([algorithms, steps, metrics, charts, annex].flat().reduce((n, i) => n + i.parity.cases, 0)).toBeGreaterThanOrEqual(4000);
  });

  it("the example is the file that the package's tests run, with what it prints", () => {
    const m = page();
    const code = read("examples/landing.mjs").trimEnd();
    expect(q(m.el, "landing-example-code")!.textContent).toBe(code);
    expect(q(m.el, "landing-example-output")!.textContent).toBe(JSON.parse(read("examples/landing.output.json")).lines.join("\n"));
    expect(Math.max(...code.split("\n").map((l) => l.length))).toBeLessThanOrEqual(90);
    m.unmount();
  });

  it("the sections in order, and their links", () => {
    const m = page();
    const ids = [...m.el.querySelectorAll("section[data-testid^='landing-']")].map((s) => s.getAttribute("data-testid")!.slice(8));
    expect(ids).toEqual(["hero", "example", "integrate", "ai", "opensource", "feedback", "tested", "privacy", "offline", "export", "roadmap"]);
    for (const [id, href] of [["preprocessing", "preprocessing"], ["training", "models/evaluation"], ["predictions", "models/predictions"], ["visualization", "charts"]]) expect(link(m.el, `landing-learn-${id}`)[1]).toBe(`#/docs/${href}`);
    expect(link(m.el, "landing-integrate-more")[1]).toBe("#/docs/integrate");
    expect(link(m.el, "landing-llms")).toEqual(["A", "llms.txt", "_blank"]);
    expect(q(m.el, "landing-llms")!.hasAttribute("download"), "llms.txt is shown, not downloaded").toBe(false);
    expect(q(m.el, "landing-llms-path")!.textContent).toBe("node_modules/spinoml/llms.txt");
    expect(link(m.el, "landing-tested-more")[1]).toBe("#/docs/accuracy");
    for (const id of ["landing-github", "landing-tested-github"]) expect(link(m.el, id)).toEqual(["A", SITE.githubUrl, "_blank"]);
    expect(q(m.el, "landing-contact")!.textContent).toBe("To contact us, please send us an email at spinoml@proton.me");
    expect(link(m.el, "landing-contact-mail")[1]).toBe("mailto:spinoml@proton.me");
    expect(q(m.el, "landing-components")!.textContent).toContain("ready-made interface components");
    m.unmount();
  });

  it("roadmap: going past the memory limits comes first", () => {
    const m = page();
    const items = [...m.el.querySelectorAll('[data-testid^="landing-roadmap-"]')];
    expect(items.map((x) => x.getAttribute("data-testid")!.slice(16))).toEqual(["resources", "vision", "more"]);
    expect(items[0]!.textContent).toMatch(/25 million values.*512 MB.*4 GB/);
    m.unmount();
  });

  it("its links lead to the Documentation, to the tutorials, to llms.txt, to GitHub, to npm or to the contact address", () => {
    const m = page();
    for (const a of m.el.querySelectorAll("a")) expect(a.getAttribute("href")).toMatch(/^(mailto:|llms\.txt$|#\/(docs|tutorials?)(\/|$)|https:\/\/(github\.com|www\.npmjs\.com)\/)/);
    m.unmount();
  });
});

describe("header and footer", () => {
  it("header: Documentation, Tutorials, GitHub, npm; the current page is marked", () => {
    route.value = parseHash("#/docs/integrate");
    const m = mount(h(Header, {}));
    expect([...m.el.querySelectorAll("nav a")].map((a) => [a.textContent, a.getAttribute("href"), a.getAttribute("target")])).toEqual([
      ["Documentation", "#/docs", null],
      ["Tutorials", "#/tutorials", null],
      ["GitHub", SITE.githubUrl, "_blank"],
      ["npm", SITE.npmUrl, "_blank"],
    ]);
    expect(q(m.el, "nav-docs")!.getAttribute("aria-current")).toBe("page");
    expect(q(m.el, "nav-tutorial")!.getAttribute("aria-current")).toBeNull();
    m.unmount();
    route.value = parseHash("#/");
  });

  it("footer: npm right after GitHub, the same kind of link", () => {
    const m = mount(h(Footer, {}));
    expect(q(m.el, "footer-github")!.nextElementSibling).toBe(q(m.el, "footer-npm"));
    expect(link(m.el, "footer-npm")).toEqual(["A", "https://www.npmjs.com/package/spinoml", "_blank"]);
    m.unmount();
  });
});

describe("the built page", () => {
  it("title, description, author, and what a shared link shows", () => {
    const html = read("dist/index.html");
    const head = html.slice(0, html.indexOf("<style>"));
    const text = TITLE.replace(/&/g, "&amp;");
    expect(head).toContain(`<meta name="description" content="${text}">`);
    expect(head).toContain(`<meta property="og:description" content="${text}">`);
    expect(head).toContain("<title>SpinoML: machine learning for Node.js</title>");
    expect(head).toContain('<meta name="author" content="Vincent Spinosa">');
  });

  it("beside it, llms.txt and the files it leads to: those of the npm package", () => {
    const files = (dir: string) => (fs.readdirSync(path.join(root, dir), { recursive: true }) as string[]).filter((f) => f.endsWith(".md")).sort();
    expect(files("dist/llms")).toEqual(files("package/llms"));
    for (const f of ["llms.txt", ...files("package/llms").map((f) => `llms/${f}`)]) expect(read(`dist/${f}`), `dist/${f} (if the Documentation changed since the last build of the website: npm run build)`).toBe(read(`package/${f}`));
  });
});
