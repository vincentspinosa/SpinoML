/** The Documentation in dist/index.html: addresses, reload, Back, search, show/hide blocks, no request. */
import { test, expect } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = `file://${path.join(repoRoot, "dist/index.html")}`;

test("the Documentation", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();
  const title = page.locator(".docs-content h1");

  await page.goto(`${indexHtml}#/docs`);
  await expect(title).toHaveText("Get Started");
  await expect(page.locator(".docs-content pre code").first()).toHaveText("npm install spinoml");
  await page.getByTestId("docs-menu-node-install").click();
  await expect(title).toHaveText("Installation & Requirements");
  await page.goBack();
  await expect(title).toHaveText("Get Started");

  await page.goto(`${indexHtml}#/docs/data/Dataset/load`);
  await page.reload();
  await expect(title).toHaveText("Dataset › load");
  await page.getByTestId("docs-search").fill("fixData");
  await expect(page.locator(".docs-menu a")).toHaveText(["fixData"]);

  await page.goto(`${indexHtml}#/docs/nope`);
  await expect(page.getByTestId("docs-not-found")).toBeVisible();

  await page.goto(`${indexHtml}#/docs/preprocessing/scaling/scaleStandard`);
  await expect(page.getByTestId("docs-import")).toHaveText('import { scaleStandard } from "spinoml/preprocessing/scaling";');
  const options = page.locator("details.docs-api", { has: page.locator(":scope > summary > span > strong", { hasText: /^options$/ }) });
  await expect(options).not.toHaveAttribute("open", "");
  await expect(options.locator(":scope > summary")).toContainText("contains columns, fitOn, withMean, withStd options");
  await options.locator(":scope > summary").click();
  await expect(options.locator(".docs-api-body strong", { hasText: "withMean" })).toBeVisible();

  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator(".docs-menu-toggle").click();
  await expect(page.getByTestId("docs-search")).toBeVisible();
  expect(external).toEqual([]);
  await ctx.close();
});
