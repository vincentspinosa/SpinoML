/**
 * The built website (dist/index.html), as a visitor sees it: every page opens without an error or a
 * request to another site, none is wider than a phone, and an unknown address opens the landing page.
 */
import { test, expect } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const url = `file://${path.join(path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../.."), "dist/index.html")}`;
const TUTORIALS = ["house-prices", "income", "digits", "air", "penguins", "customers", "http-api", "nextjs"];
const PAGES = ["#/", "#/docs", "#/docs/start", "#/docs/integrate/http-api", "#/docs/models/metrics", "#/docs/accuracy", "#/docs/scikit-learn", "#/tutorials", ...TUTORIALS.map((t) => `#/tutorials/${t}`), "#/legal/mentions", "#/legal/privacy", "#/legal/cookies", "#/nowhere"];

test("every page: no error, no external request, no overflow on a phone", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const problems: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) problems.push(`request to ${r.url()}`);
  });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => problems.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") problems.push(m.text());
  });
  for (const p of PAGES) {
    await page.goto(url + p);
    await expect(page.locator("main h1").first(), p).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), { message: p }).toBeLessThanOrEqual(0);
  }
  await expect(page.getByTestId("landing-hero")).toBeVisible();
  expect(problems).toEqual([]);
  await ctx.close();
});

test("landing page: its buttons, and the menu on a phone", async ({ page }) => {
  await page.goto(url);
  await page.getByTestId("landing-docs").click();
  await expect(page.getByTestId("nav-docs")).toHaveAttribute("aria-current", "page");
  await page.getByTestId("brand-home").click();
  await page.getByTestId("landing-tutorial").click();
  await expect(page.getByTestId("nav-tutorial")).toHaveAttribute("aria-current", "page");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByTestId("menu-toggle").click();
  await page.getByTestId("nav-docs").click();
  await expect(page.getByTestId("nav-docs")).toHaveAttribute("aria-current", "page");
});
