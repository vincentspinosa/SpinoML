/**
 * SDK → No-Code round trip (SDK Implementation, Step 8 E T5): files the Node.js SDK writes are
 * uploaded into dist/index.html — the model file into Predict, the model and training
 * configurations into Train a Model, the model outputs into Visualize Data — and each is accepted
 * with No-Code's own success message (no error).
 * The SDK files are made first with the built package (`npm run sdk:build`).
 */
import { test, expect, type Page } from "playwright/test";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");

async function sdkFiles(out: string): Promise<{ model: string; outputs: string; config: string; training: string }> {
  const sdk = (await import(path.join(repoRoot, "sdk/node/dist/index.js"))) as typeof import("../../sdk/node/src/index");
  const data = await sdk.Dataset.tutorial();
  const model = new sdk.LogisticRegression();
  const r = await model.train("diagnosis", data);
  const files = {
    model: await r.model.save(path.join(out, "sdk_model.json")),
    outputs: await r.saveOutputs(path.join(out, "sdk_outputs.json")),
    config: await model.saveConfig(path.join(out, "sdk_model-config.json")),
    training: await r.saveTrainingConfig(path.join(out, "sdk_training-config.json")),
  };
  await sdk.SpinoML.close();
  return files;
}

async function upload(page: Page, testId: string, file: string): Promise<void> {
  await page.setInputFiles(`[data-testid="${testId}-file"]`, file);
}

async function noErrorToast(page: Page): Promise<void> {
  await page.waitForTimeout(300);
  await expect(page.getByTestId("toast-error")).toHaveCount(0);
}

test("SDK → No-Code: the SDK's files are accepted by Predict, Train and Visualize", async ({ browser }) => {
  test.setTimeout(240_000);
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-sdk-rt-"));
  const files = await sdkFiles(out);
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();
  // The training data, so Train can match the configurations' columns by name.
  await page.goto(`file://${indexHtml}#/data/import`);
  await page.setInputFiles('[data-testid="csv-file"]', path.join(repoRoot, "src/assets/breast-cancer-dataset.csv"));
  await expect(page.getByTestId("commit-ok")).toBeVisible({ timeout: 20_000 });

  // Predict: the model file.
  await page.goto(`file://${indexHtml}#/predict`);
  await upload(page, "predict-upload", files.model);
  await expect(page.getByTestId("predict-model-0")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId("toast-success").first()).toBeVisible();
  await noErrorToast(page);

  // Train a Model: the model configuration, then the training configuration (all columns found).
  await page.goto(`file://${indexHtml}#/models/configuration`);
  await upload(page, "train-upload", files.config);
  await expect(page.getByTestId("toast-success").filter({ hasText: "Model configuration loaded." })).toBeVisible({ timeout: 20_000 });
  await upload(page, "train-upload-config", files.training);
  await expect(page.getByTestId("toast-success").filter({ hasText: /^Training configuration loaded\./ })).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId("toasts")).not.toContainText("not found");
  await noErrorToast(page);

  // Visualize Data: the model outputs.
  await page.goto(`file://${indexHtml}#/visualize`);
  await upload(page, "charts-upload-outputs", files.outputs);
  await expect(page.getByTestId("toast-success").last()).toBeVisible({ timeout: 20_000 });
  await noErrorToast(page);

  expect(external).toEqual([]);
  await ctx.close();
});
