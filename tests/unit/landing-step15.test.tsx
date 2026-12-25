// @vitest-environment jsdom
/** SDK Implementation, Step 15: the hero subtitle's npm link, the No-Code / NodeJS card, the footer's npm button, the page's meta elements. */
import "fake-indexeddb/auto";
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { Footer } from "../../src/ui/shell/Footer";
import { LandingPage } from "../../src/ui/pages/landing/LandingPage";
import { SITE } from "../../src/legal/site";
import en from "../../src/locales/en.json";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const NPM = "https://www.npmjs.com/package/spinoml";
const q = (el: Element, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;

describe("Step 15", () => {
  it("the npm package's address", () => {
    expect(SITE.npmUrl).toBe(NPM);
  });

  it("hero subtitle: '… & as a npm package.', npm linking to the package in a new tab", () => {
    const m = mount(h(LandingPage, {}));
    const sub = q(m.el, "landing-subtitle")!;
    expect(sub.textContent).toBe("Data Preprocessing, 24 types of ML Models, Data Visualization: in No-Code, & as a npm package.");
    const a = q(m.el, "landing-npm")!;
    expect([a.tagName, a.textContent, a.getAttribute("href"), a.getAttribute("target"), a.getAttribute("rel")]).toEqual(["A", "npm", NPM, "_blank", "noopener noreferrer"]);
    m.unmount();
  });

  it("the No-Code / NodeJS card: between the open-source and feedback sections (they switched places on 25 Dec), its title, text and npm link", () => {
    const m = mount(h(LandingPage, {}));
    const ids = [...m.el.querySelectorAll("section[data-testid^='landing-']")].map((s) => s.getAttribute("data-testid"));
    const at = ids.indexOf("landing-paths");
    expect(ids[at - 1]).toBe("landing-opensource");
    expect(ids[at + 1]).toBe("landing-feedback");
    const card = q(m.el, "landing-paths")!;
    expect(card.classList.contains("landing-paths")).toBe(true);
    expect(card.querySelector("h2")!.textContent).toBe("Create in No-Code. Analyze with NodeJS. Or vice versa.");
    expect(card.querySelector("p")!.textContent).toBe("We built SpinoML to make it useful for everyone: an ML researcher can focus on pure maths with our No-Code version, and a software engineer can automate Model inference with our npm package.");
    const a = q(m.el, "landing-paths-npm")!;
    expect([a.textContent, a.getAttribute("href"), a.getAttribute("target")]).toEqual(["npm", NPM, "_blank"]);
    m.unmount();
  });

  it("the card's style: the privacy card's, in violet", () => {
    const css = fs.readFileSync(path.join(root, "src/styles/app.css"), "utf8");
    const rule = (sel: string) => new RegExp(`\\n${sel.replace(".", "\\.")} \\{([^}]*)\\}`).exec(css)![1]!;
    expect(rule(".landing-paths")).toBe(rule(".landing-privacy").replace(/--color-blue/g, "--color-violet"));
    expect(rule(".landing-paths h2")).toBe(rule(".landing-privacy h2"));
    expect(rule(".landing-paths p")).toBe(rule(".landing-privacy p"));
  });

  it("footer: an npm button right after GitHub, the same kind of link, in a new tab", () => {
    const m = mount(h(Footer, {}));
    const gh = q(m.el, "footer-github")!;
    const npm = q(m.el, "footer-npm")!;
    expect(gh.nextElementSibling).toBe(npm);
    expect([npm.tagName, npm.textContent, npm.getAttribute("href"), npm.getAttribute("target"), npm.getAttribute("rel"), npm.className]).toEqual(["A", "npm", NPM, "_blank", "noopener noreferrer", gh.className]);
    m.unmount();
  });

  it("roadmap: the WebAssembly limits, then Computer Vision foundation models (titles and texts)", () => {
    const m = mount(h(LandingPage, {}));
    const items = [...q(m.el, "landing-roadmap")!.querySelectorAll("li")].map((li) => [li.querySelector("h3")!.textContent, li.querySelector("p")!.textContent]);
    expect(items.slice(0, 2)).toEqual([
      ["Breaking free from the limits of WebAssembly", "WebAssembly is fast, but its memory size is limited to 4GB. This will be resolved soon."],
      ["Once the limit on memory size is removed: integrate Computer Vision foundation models", "And users are very welcome to tell us which models would be of most use to them ;)"],
    ]);
    m.unmount();
  });

  it("landing texts of 25 Dec: the models' built-in defaults, the preprocessing card, open source", () => {
    const m = mount(h(LandingPage, {}));
    expect(q(m.el, "landing-engine-training")!.querySelector("p")!.textContent).toBe("Regression, Classification, Clustering…: the architecture and parameter values of the models are built-in, while also being configurable up to the smallest detail. Whether you want to create a model in one click / line of code, make deep research to find the last 0.01% of performance, or anything in between: this is possible.");
    expect(q(m.el, "landing-engine-preprocessing")!.querySelector("p")!.textContent).toBe("Import CSV/TXT/TSV datasets, inspect, analyze, fix their errors and merge them as needed, handle missing values & outliers, normalize, scale, transform, modify, one-hot-encode, reshape, apply formulas to data... We tried to think about everything ;)");
    expect(q(m.el, "landing-opensource")!.querySelector("p")!.textContent).toBe("100% of our codebase is accessible to everyone, today and forever. We do not invent algorithms: just try to give an alternative to coding & Python for their use, as we believe that researchers should be able to focus on maths, and not programming syntax, and that developers should have the option to use the browser to output their results, and not be limited to a terminal screen.");
    m.unmount();
  });

  it("the publicly tested card: after feedback, before privacy; its title, text, GitHub link and orange style", () => {
    const m = mount(h(LandingPage, {}));
    const ids = [...m.el.querySelectorAll("section[data-testid^='landing-']")].map((s) => s.getAttribute("data-testid"));
    const from = ids.indexOf("landing-opensource");
    expect(ids.slice(from, from + 5)).toEqual(["landing-opensource", "landing-paths", "landing-feedback", "landing-tested", "landing-privacy"]);
    const card = q(m.el, "landing-tested")!;
    expect(card.classList.contains("landing-tested")).toBe(true);
    expect(card.querySelector("h2")!.textContent).toBe("Every computation we provide is publicly tested against its trusted Python benchmark");
    expect(card.querySelector("p")!.textContent).toBe("Numpy and Scipy for pure maths, Sklearn and Pytorch for Model training & inference, Pandas for operations on data: if we provide something to use, we also provide proof that you can use it. The Readme in our GitHub repo describes the step by step process to reproduce, once our codebase downloaded, the 1900+ tests we use to validate the computations. The full testing suite can be launched with one command, and each step of the short process to get there is described.");
    const a = q(m.el, "landing-tested-github")!;
    expect([a.textContent, a.getAttribute("href"), a.getAttribute("target"), a.getAttribute("rel")]).toEqual(["GitHub", SITE.githubUrl, "_blank", "noopener noreferrer"]);
    const footer = mount(h(Footer, {}));
    expect(a.getAttribute("href")).toBe(q(footer.el, "footer-github")!.getAttribute("href"));
    footer.unmount();
    const css = fs.readFileSync(path.join(root, "src/styles/app.css"), "utf8");
    const rule = (sel: string) => new RegExp(`\\n${sel.replace(".", "\\.")} \\{([^}]*)\\}`).exec(css)![1]!;
    expect(rule(".landing-tested")).toBe(rule(".landing-privacy").replace(/--color-blue/g, "--color-orange"));
    expect(rule(".landing-tested h2")).toBe(rule(".landing-privacy h2"));
    m.unmount();
  });

  it("the built page: description (the hero title), keywords and author", () => {
    const html = fs.readFileSync(path.join(root, "dist/index.html"), "utf8");
    const head = html.slice(0, html.indexOf("</head>"));
    expect(head).toContain(`<meta name="description" content="${en["landing.hero.title"].replace(/&/g, "&amp;")}">`);
    expect(en["landing.hero.title"]).toBe("Create, Train, and Deploy ML Models, for free, & with absolute data privacy.");
    expect(head).toContain('<meta name="keywords" content="Machine Learning, ML, Deep Learning, Data, Free, Private">');
    expect(head).toContain('<meta name="author" content="Vincent Spinosa">');
  });
});
