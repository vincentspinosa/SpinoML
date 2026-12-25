/**
 * Browser ↔ Node parity (SDK Implementation, Step 13, A T2): the same training in dist/index.html
 * (Chromium's V8) and in the Node.js SDK (Node's V8), for six representative algorithms (linear,
 * logistic, random forest, gradient boosting, MLP, k-means). The downloaded model file and model
 * outputs must equal the SDK's exactly (the same Wasm binary on V8 in both): only the creation
 * time, the timings and the digest that covers them may differ.
 * The SDK is used from its build (`npm run sdk:build` first).
 */
import { test, expect, type Page } from "playwright/test";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");
const tutorial = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");

/** Algorithm, target (null: none), its label on the result card; the non-numeric column is left out where it is a feature. */
const CASES: Array<[string, string | null, string]> = [
  ["linear_regression", "area_mean", "Linear regression"],
  ["logistic_regression", "diagnosis", "Logistic regression"],
  ["random_forest_classifier", "diagnosis", "Random forest"],
  ["gradient_boosting_classifier", "diagnosis", "Gradient boosting"],
  ["mlp", "diagnosis", "Neural network"],
  ["kmeans", null, "K-Means"],
];

type ModelFile = { details: Record<string, unknown>; manifest: Record<string, unknown>; payloadDigest: string };
const noClock = (m: ModelFile) => ({ ...m, details: { ...m.details, createdAt: "", timings: null }, manifest: { ...m.manifest, payloadDigest: "" }, payloadDigest: "" });

test("browser ↔ Node: the same model and outputs, exactly", async ({ browser }) => {
  test.setTimeout(400_000);
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-parity-"));
  // The SDK's trainings (Node V8).
  const sdk = (await import(path.join(repoRoot, "sdk/node/dist/index.js"))) as typeof import("../../sdk/node/src/index");
  const data = await sdk.Dataset.load(tutorial);
  const node: Record<string, { model: unknown; outputs: unknown }> = {};
  for (const [alg, target] of CASES) {
    const r = await new sdk.Model(alg).train(target, data, alg === "linear_regression" || alg === "kmeans" ? { features: { exclude: ["diagnosis"] } } : {});
    node[alg] = { model: r.model.toJSON(), outputs: JSON.parse(fs.readFileSync(await r.saveOutputs(path.join(out, `${alg}_sdk_outputs.json`)), "utf8")) };
  }
  await sdk.SpinoML.close();

  // The website's (Chromium V8).
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();
  const save = async (p: Page, testId: string, name: string) => {
    const [d] = await Promise.all([p.waitForEvent("download"), p.getByTestId(testId).click()]);
    const file = path.join(out, name);
    await d.saveAs(file);
    return JSON.parse(fs.readFileSync(file, "utf8")) as unknown;
  };
  await page.goto(`file://${indexHtml}#/data/import`);
  await page.setInputFiles('[data-testid="csv-file"]', tutorial);
  await expect(page.getByTestId("commit-ok")).toBeVisible({ timeout: 20_000 });
  for (const [alg, target, label] of CASES) {
    await page.getByTestId("nav-train").click();
    await page.getByTestId("model-tab-create").click();
    await page.getByTestId("train-algorithm").selectOption(alg);
    await page.getByTestId("model-tab-config").click();
    const value = target ? await page.locator('[data-testid="train-target"] option').filter({ hasText: target }).first().getAttribute("value") : "";
    await page.getByTestId("train-target").selectOption(value!);
    await page.waitForTimeout(300);
    // "Leave them out": the non-numeric column (diagnosis) when it is a feature (it stays left out afterwards).
    if (await page.getByTestId("train-fix-leave-out").count()) await page.getByTestId("train-fix-leave-out").click();
    await page.getByTestId("train-fit").click();
    await expect(page.getByTestId("train-result")).toContainText(label, { timeout: 120_000 });
    const model = (await save(page, "train-export-model", `${alg}_model.json`)) as ModelFile;
    const outputs = await save(page, "train-export-outputs", `${alg}_outputs.json`);
    expect(noClock(model), alg).toEqual(noClock(node[alg]!.model as ModelFile));
    expect(outputs, alg).toEqual(node[alg]!.outputs);
  }
  expect(external).toEqual([]);
  fs.rmSync(out, { recursive: true, force: true });
  await ctx.close();
});
