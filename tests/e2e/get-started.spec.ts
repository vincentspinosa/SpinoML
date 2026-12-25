/**
 * Get Started walkthrough (MVP plan M7.3, 11.2): the five steps of the documentation's Get Started
 * page, done as written — the app in one tab next to the documentation, as a reader would — so the
 * walkthrough cannot rot.
 * With SPINOML_DOC_SHOTS=1 it also writes the screenshots used by the page (PNG, then converted to
 * WebP into src/docs/img/).
 */
import { test, expect, type Page } from "playwright/test";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");
const shots = process.env.SPINOML_DOC_SHOTS === "1";

async function shoot(page: Page, dir: string, name: string, testId: string): Promise<void> {
  if (!shots) return;
  await page.addStyleTag({ content: ".toasts, .jobs-panel { display: none !important; }" });
  await page.getByTestId(testId).first().scrollIntoViewIfNeeded();
  await page.evaluate(() => window.scrollBy(0, -90));
  await page.screenshot({ path: path.join(dir, `${name}.png`) });
}

test("Get Started: the five documented steps", async ({ browser }) => {
  test.setTimeout(300_000);
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-gs-"));
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const doc = await ctx.newPage();
  await doc.goto(`file://${indexHtml}#/docs/start`);
  await expect(doc.locator("#step-1")).toBeVisible();
  const link = (href: string) => doc.locator(`.docs-content a[href="${href}"]`).first();

  // 1. Download the tutorial dataset.
  const [d1] = await Promise.all([doc.waitForEvent("download"), doc.getByTestId("docs-tutorial-download").click()]);
  const csv = path.join(out, "breast-cancer-dataset.csv");
  await d1.saveAs(csv);

  // 2. Data → Preprocessing in a new tab: import, Delete ID column, Min-max scale (Type rule), Train – validation stratified by diagnosis.
  const [prep] = await Promise.all([ctx.waitForEvent("page"), link("#/data/import").click()]);
  await prep.setInputFiles('[data-testid="csv-file"]', csv);
  await expect(prep.getByTestId("commit-ok")).toBeVisible({ timeout: 20_000 });
  await prep.getByTestId("imp-switch-prep-bottom").click();
  await prep.getByTestId("sb-cat-delete_id").click();
  await expect(prep.getByTestId("sb-delid-name-0")).toContainText("id");
  // The palette closes once a step is added: open it again for the next one.
  if (!(await prep.getByTestId("sb-cat-normalization").isVisible())) await prep.getByTestId("sb-add-action").click();
  await prep.getByTestId("sb-cat-normalization").click();
  await prep.getByTestId("sb-add-scale_minmax").click();
  await prep.getByTestId("sb-cols-1-add-rule").selectOption("type");
  await prep.getByTestId("sb-out-train_val").check();
  await expect(prep.getByTestId("sb-out-part-0")).toHaveValue("80");
  if (!(await prep.getByTestId("sb-out-stratify").isChecked())) await prep.getByTestId("sb-out-stratify").check();
  await prep.getByTestId("sb-out-stratify-col").selectOption({ label: "diagnosis" });
  await prep.getByTestId("sb-run").click();
  await expect(prep.getByTestId("sb-done")).toBeVisible({ timeout: 30_000 });
  await shoot(prep, out, "start-2", "sb-steps");
  await prep.getByTestId("sb-download-parts").click();
  const [dz] = await Promise.all([prep.waitForEvent("download"), prep.getByTestId("download-choice-zip").click()]);
  expect(dz.suggestedFilename()).toMatch(/^spinoml_processed-dataset_.*\.zip$/);

  // 3. Train in the same tab: the train part, target diagnosis, Neural network (MLP), Train, download the model.
  const train = prep;
  await train.getByTestId("nav-train").click();
  // Model Creation first (the model), then Train a Model (the data).
  await train.getByTestId("model-tab-create").click();
  await train.getByTestId("train-algorithm").selectOption("mlp");
  await train.getByTestId("model-tab-config").click();
  const trainOpt = await train.locator('[data-testid="train-dataset"] option').filter({ hasText: "— train" }).first().getAttribute("value");
  await train.getByTestId("train-dataset").selectOption(trainOpt!);
  const diag = await train.locator('[data-testid="train-target"] option').filter({ hasText: "diagnosis" }).first().getAttribute("value");
  await train.getByTestId("train-target").selectOption(diag!);
  await train.getByTestId("train-fit").click();
  await expect(train.getByTestId("train-metrics")).toBeVisible({ timeout: 120_000 });
  await shoot(train, out, "start-3", "train-metrics");
  const [dm] = await Promise.all([train.waitForEvent("download"), train.getByTestId("train-export-model").click()]);
  const model = path.join(out, "model.json");
  await dm.saveAs(model);

  // 4. Predict in the same tab: the model trained in this session, the validation part, Make predictions.
  const pr = prep;
  await pr.getByTestId("nav-predict").click();
  await pr.getByTestId("predict-add-session").selectOption({ index: 1 });
  const valOpt = await pr.locator('[data-testid="predict-dataset"] option').filter({ hasText: "validation" }).first().getAttribute("value");
  await pr.getByTestId("predict-dataset").selectOption(valOpt!);
  await expect(pr.getByTestId("predict-check-0")).toContainText("metrics will be computed");
  await pr.getByTestId("predict-run").click();
  await expect(pr.getByTestId("predict-metrics-0")).toBeVisible({ timeout: 60_000 });
  await shoot(pr, out, "start-4", "predict-results");

  // 5. Download what you want to keep: the predictions, with a name that says what the file is.
  await expect(pr.getByTestId("keep-notice")).toContainText("please download anything you might need again");
  const [dp] = await Promise.all([pr.waitForEvent("download"), pr.getByTestId("predict-download-0").click()]);
  expect(dp.suggestedFilename()).toMatch(/^spinoml_predictions_.*\.csv$/);

  expect(external).toEqual([]);
  if (shots) console.log(`Screenshots in ${out}`);
  await ctx.close();
});
