import { test, expect } from "playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";
import fs from "node:fs";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");

test.beforeAll(() => {
  if (!fs.existsSync(indexHtml)) {
    throw new Error("dist/index.html missing — run npm run build first");
  }
});

test("file:// opens, Wasm starts, import works, old addresses redirect", async ({
  page,
}) => {
  await page.goto(`file://${indexHtml}`);
  await expect(page.getByTestId("brand-home")).toBeVisible();
  await expect(page.getByTestId("landing-hero")).toBeVisible();

  // The Wasm check is silent (MVP D18): computation pages open without the engine gate.
  await page.getByTestId("nav-data").click();
  await expect(page.getByTestId("data-tab-import")).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("wasm-gate")).toHaveCount(0);
  // Import never offers to delete ID columns (MVP D6).
  await expect(page.getByTestId("id-policy")).toHaveCount(0);

  // Choose → automatic scan → columns → add to session, with an in-page file.
  await page.setInputFiles('[data-testid="csv-file"]', {
    name: "tiny.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("a,b\n1,2\n3,4\n"),
  });
  await page.getByTestId("scan-dataset").click();
  await expect(page.getByTestId("infer-table")).toBeVisible();
  await expect(page.getByTestId("commit-ok")).toBeVisible({ timeout: 10_000 });

  // Old addresses redirect (MVP M1); removed developer pages lead to the start page.
  await page.goto(`file://${indexHtml}#/charts`);
  await expect(page.getByTestId("charts-page")).toBeVisible();
  await page.goto(`file://${indexHtml}#/developer/tests`);
  await expect(page.getByTestId("landing-hero")).toBeVisible();
});

// Step 0 (Tests Completeness Scan), N11: at phone width, no page overflows sideways (the overflow found by
// hand during Step 15 had no test).
test("phone width: no page is wider than the screen", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const page = await ctx.newPage();
  const routes = ["", "#/data/import", "#/data/datasets", "#/data/fix", "#/data/prepare", "#/models/create", "#/models/configuration", "#/predict", "#/visualize", "#/docs", "#/docs/start", "#/docs/nocode", "#/docs/nodejs", "#/legal/privacy", "#/legal/mentions", "#/legal/cookies", "#/system"];
  const wide: string[] = [];
  for (const r of routes) {
    await page.goto(`file://${indexHtml}${r}`);
    await page.waitForLoadState("load");
    await page.waitForTimeout(300);
    const w = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, client: document.documentElement.clientWidth }));
    if (w.scroll > w.client + 1) wide.push(`${r || "#/"}: ${w.scroll} px for a ${w.client} px screen`);
  }
  expect(wide).toEqual([]);
  await ctx.close();
});
