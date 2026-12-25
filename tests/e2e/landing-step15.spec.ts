/**
 * Landing page, footer and meta content (SDK Implementation, Step 15) in dist/index.html: the hero
 * subtitle's npm link, the purple No-Code / NodeJS card between the feedback and open-source
 * sections, the footer's npm button right of GitHub, the meta elements; no external request.
 */
import { test, expect } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");
const NPM = "https://www.npmjs.com/package/spinoml";

test("Step 15: hero, the No-Code / NodeJS card, the footer's npm button, the meta elements", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();
  await page.goto(`file://${indexHtml}`);
  await expect(page.getByTestId("landing-hero")).toBeVisible();

  // Meta elements.
  await expect(page.locator('meta[name="description"]')).toHaveAttribute("content", "Create, Train, and Deploy ML Models, for free, & with absolute data privacy.");
  await expect(page.locator('meta[name="keywords"]')).toHaveAttribute("content", "Machine Learning, ML, Deep Learning, Data, Free, Private");
  await expect(page.locator('meta[name="author"]')).toHaveAttribute("content", "Vincent Spinosa");
  expect(await page.locator('meta[name="description"]').getAttribute("content")).toBe(await page.getByTestId("landing-hero").locator("h1").textContent());

  // Hero subtitle.
  await expect(page.getByTestId("landing-subtitle")).toHaveText("Data Preprocessing, 24 types of ML Models, Data Visualization: in No-Code, & as a npm package.");
  await expect(page.getByTestId("landing-npm")).toHaveAttribute("href", NPM);
  await expect(page.getByTestId("landing-npm")).toHaveAttribute("target", "_blank");

  // The card, its place and its colours (violet where the privacy card is blue).
  const card = page.getByTestId("landing-paths");
  await expect(card.locator("h2")).toHaveText("Create in No-Code. Analyze with NodeJS. Or vice versa.");
  await expect(card.locator("p")).toHaveText("We built SpinoML to make it useful for everyone: an ML researcher can focus on pure maths with our No-Code version, and a software engineer can automate Model inference with our npm package.");
  await expect(page.getByTestId("landing-paths-npm")).toHaveAttribute("href", NPM);
  await expect(page.getByTestId("landing-paths-npm")).toHaveAttribute("target", "_blank");
  const order = await page.locator("section[data-testid^='landing-']").evaluateAll((s) => s.map((x) => x.getAttribute("data-testid")));
  expect(order.slice(order.indexOf("landing-paths") - 1, order.indexOf("landing-paths") + 2)).toEqual(["landing-opensource", "landing-paths", "landing-feedback"]);
  const style = (testId: string) => page.getByTestId(testId).evaluate((el) => {
    const s = getComputedStyle(el);
    return { left: s.borderLeftColor, leftWidth: s.borderLeftWidth, radius: s.borderTopLeftRadius, padding: s.padding, shadow: s.boxShadow !== "none" };
  });
  const violet = await page.evaluate(() => {
    const d = document.createElement("div");
    d.style.color = "var(--color-violet)";
    document.body.append(d);
    const c = getComputedStyle(d).color;
    d.remove();
    return c;
  });
  const paths = await style("landing-paths");
  const privacy = await style("landing-privacy");
  expect(paths.left).toBe(violet);
  expect({ ...paths, left: "" }).toEqual({ ...privacy, left: "" });

  // Footer: npm right of GitHub, the same look, in a new tab.
  const gh = page.getByTestId("footer-github");
  const npm = page.getByTestId("footer-npm");
  await expect(npm).toHaveText("npm");
  await expect(npm).toHaveAttribute("href", NPM);
  await expect(npm).toHaveAttribute("target", "_blank");
  const [bg, bn] = [await gh.boundingBox(), await npm.boundingBox()];
  expect(bn!.x).toBeGreaterThan(bg!.x + bg!.width - 1);
  const look = (l: typeof gh) => l.evaluate((el) => {
    const s = getComputedStyle(el);
    return [s.color, s.fontSize, s.fontWeight, s.textDecorationLine, s.padding];
  });
  expect(await look(npm)).toEqual(await look(gh));

  // The publicly tested card (25 Dec): after feedback, orange where the privacy card is blue, its GitHub link.
  const tested = page.getByTestId("landing-tested");
  await expect(tested.locator("h2")).toHaveText("Every computation we provide is publicly tested against its trusted Python benchmark");
  await expect(page.getByTestId("landing-tested-github")).toHaveAttribute("href", "https://github.com/vincentspinosa/SpinoML");
  await expect(page.getByTestId("landing-tested-github")).toHaveAttribute("target", "_blank");
  expect(order.slice(order.indexOf("landing-opensource"), order.indexOf("landing-opensource") + 5)).toEqual(["landing-opensource", "landing-paths", "landing-feedback", "landing-tested", "landing-privacy"]);
  const orange = await page.evaluate(() => {
    const d = document.createElement("div");
    d.style.color = "var(--color-orange)";
    document.body.append(d);
    const c = getComputedStyle(d).color;
    d.remove();
    return c;
  });
  const testedStyle = await style("landing-tested");
  expect(testedStyle.left).toBe(orange);
  expect({ ...testedStyle, left: "" }).toEqual({ ...privacy, left: "" });

  // Phone width: nothing overflows, once the header has folded its links into the menu (it does
  // that from a resize handler, a moment after the resize, so the check waits for it).
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  expect(external).toEqual([]);
  await ctx.close();
});
