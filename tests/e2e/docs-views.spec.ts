/**
 * The Documentation's two views in dist/index.html (SDK Implementation, Step 14, D T1–T5):
 * addresses, the switch both ways with Back / Forward and a reload, the search limited to the
 * current view, the old addresses, and a NodeJS view's show/hide blocks.
 */
import { test, expect } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = `file://${path.join(repoRoot, "dist/index.html")}`;
const hashOf = (url: string) => url.slice(url.indexOf("#"));

test("Step 14: the No-Code and NodeJS Documentation views", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();

  // T1: #/docs → the No-Code view, at #/docs/nocode.
  await page.goto(`${indexHtml}#/docs`);
  await expect(page.locator('[data-testid="docs-page"][data-mode="nocode"]')).toBeVisible();
  await expect.poll(() => hashOf(page.url())).toBe("#/docs/nocode");
  await expect(page.getByTestId("docs-switch")).toHaveText("Switch to NodeJS Documentation");

  // T2: each view opened directly.
  await page.goto(`${indexHtml}#/docs/nodejs`);
  await expect(page.locator('[data-testid="docs-page"][data-mode="nodejs"]')).toBeVisible();
  await expect(page.locator(".docs-content h1")).toHaveText("Get Started");
  await expect(page.locator(".docs-content pre code").first()).toHaveText("npm install spinoml");
  await expect(page.getByTestId("docs-menu-node-install")).toHaveText("Installation & Requirements");
  await page.goto(`${indexHtml}#/docs/nocode/models`);
  await expect(page.locator(".docs-content h1")).toHaveText("Create Model");

  // T3: switch both ways; Back and Forward restore each view; a reload keeps it.
  await page.goto(`${indexHtml}#/docs/nocode`);
  await page.getByTestId("docs-switch").click();
  await expect.poll(() => hashOf(page.url())).toBe("#/docs/nodejs");
  await expect(page.locator('[data-testid="docs-page"][data-mode="nodejs"]')).toBeVisible();
  await page.getByTestId("docs-switch").click();
  await expect.poll(() => hashOf(page.url())).toBe("#/docs/nocode");
  await page.goBack();
  await expect(page.locator('[data-testid="docs-page"][data-mode="nodejs"]')).toBeVisible();
  await page.goForward();
  await expect(page.locator('[data-testid="docs-page"][data-mode="nocode"]')).toBeVisible();
  await page.goto(`${indexHtml}#/docs/nodejs/data/Dataset/load`);
  await page.reload();
  await expect(page.locator(".docs-content h1")).toHaveText("Dataset › load");

  // T4: the search covers the current view only.
  await page.getByTestId("docs-search").fill("fixData");
  await expect(page.locator(".docs-menu a", { hasText: "fixData" })).toHaveCount(1);
  await page.goto(`${indexHtml}#/docs/nocode`);
  await page.getByTestId("docs-search").fill("fixData");
  await expect(page.locator(".docs-menu a")).toHaveCount(0);
  await page.getByTestId("docs-search").fill("Local Usage");
  await expect(page.locator(".docs-menu a", { hasText: "Local Usage" })).toHaveCount(1);
  await page.goto(`${indexHtml}#/docs/nodejs`);
  await page.getByTestId("docs-search").fill("Local Usage");
  await expect(page.locator(".docs-menu a")).toHaveCount(0);

  // T5: the old address of a topic.
  await page.goto(`${indexHtml}#/docs/preprocess/scale_standard`);
  await expect.poll(() => hashOf(page.url())).toBe("#/docs/nocode/preprocess/scale_standard");
  await expect(page.locator(".docs-content h1")).toHaveText("Standardize (z-score)");

  // A NodeJS view: the import first, show/hide blocks closed with their summary visible.
  await page.goto(`${indexHtml}#/docs/nodejs/preprocessing/scaling/scaleStandard`);
  await expect(page.getByTestId("docs-import")).toHaveText('import { scaleStandard } from "spinoml/preprocessing/scaling";');
  const options = page.locator("details.docs-api", { has: page.locator(":scope > summary > span > strong", { hasText: /^options$/ }) });
  await expect(options).not.toHaveAttribute("open", "");
  await expect(options.locator(":scope > summary")).toContainText("contains columns, fit_on, with_mean, with_std options");
  await options.locator(":scope > summary").click();
  await expect(options.locator(".docs-api-body strong", { hasText: "with_mean" })).toBeVisible();
  await expect(page.getByTestId("docs-example")).toContainText("const new_dataset = await scaleStandard(raw_dataset");

  // Phone width: the switch is full width, above the search.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator(".docs-menu-toggle").click();
  const [sw, search] = [await page.getByTestId("docs-switch").boundingBox(), await page.getByTestId("docs-search").boundingBox()];
  expect(sw!.y).toBeLessThan(search!.y);
  expect(Math.abs(sw!.width - search!.width)).toBeLessThan(2);
  expect(external).toEqual([]);
  await ctx.close();
});
