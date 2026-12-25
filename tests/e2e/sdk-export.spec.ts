/**
 * Browser-exported files for the SDK (SDK Implementation, Step 3 B): in dist/index.html, the
 * tutorial dataset is preprocessed (Delete ID column, Min-max scale, Train – validation stratified
 * by diagnosis), then three models are trained on the train part; the script, the two processed
 * parts and each model's model, outputs, metrics and training configuration are downloaded.
 * The SDK's tests read these files (tests/fixtures/sdk/) to prove the Node package reads what the
 * website writes.
 * With SPINOML_SDK_FIXTURES=1 the files are written into tests/fixtures/sdk/ (to regenerate them);
 * otherwise into a temporary folder, and only checked.
 */
import { test, expect, type Page } from "playwright/test";
import { runReference } from "../accuracy/python";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { unzip } from "../../src/project/zip";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const indexHtml = path.join(repoRoot, "dist/index.html");
const tutorial = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");
const write = process.env.SPINOML_SDK_FIXTURES === "1";
const ALGORITHMS = ["logistic_regression", "random_forest_classifier", "mlp"] as const;

test("SDK fixtures: the files the website exports", async ({ browser }) => {
  test.setTimeout(400_000);
  const out = write ? path.join(repoRoot, "tests/fixtures/sdk") : fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-sdk-"));
  fs.mkdirSync(out, { recursive: true });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  const external: string[] = [];
  ctx.on("request", (r) => {
    if (!/^(file|data|blob):/.test(r.url())) external.push(r.url());
  });
  const page = await ctx.newPage();

  /** Clicks a download button and saves the file as `name` + the downloaded file's extension. */
  async function save(p: Page, testId: string, name: string): Promise<string> {
    const [d] = await Promise.all([p.waitForEvent("download"), p.getByTestId(testId).click()]);
    const file = path.join(out, name + path.extname(d.suggestedFilename()));
    await d.saveAs(file);
    return file;
  }

  // Preprocessing: the Get Started script.
  await page.goto(`file://${indexHtml}#/data/import`);
  await page.setInputFiles('[data-testid="csv-file"]', tutorial);
  await expect(page.getByTestId("commit-ok")).toBeVisible({ timeout: 20_000 });
  await page.getByTestId("imp-switch-prep-bottom").click();
  await page.getByTestId("sb-cat-delete_id").click();
  if (!(await page.getByTestId("sb-cat-normalization").isVisible())) await page.getByTestId("sb-add-action").click();
  await page.getByTestId("sb-cat-normalization").click();
  await page.getByTestId("sb-add-scale_minmax").click();
  await page.getByTestId("sb-cols-1-add-rule").selectOption("type");
  await page.getByTestId("sb-out-train_val").check();
  if (!(await page.getByTestId("sb-out-stratify").isChecked())) await page.getByTestId("sb-out-stratify").check();
  await page.getByTestId("sb-out-stratify-col").selectOption({ label: "diagnosis" });
  await page.getByTestId("sb-run").click();
  await expect(page.getByTestId("sb-done")).toBeVisible({ timeout: 30_000 });
  const script = await save(page, "sb-download-script", "script");
  await page.getByTestId("sb-download-parts").click();
  const zip = await save(page, "download-choice-zip", "processed");
  for (const e of await unzip(new Uint8Array(fs.readFileSync(zip)))) fs.writeFileSync(path.join(out, path.basename(e.path)), e.data);
  fs.rmSync(zip);

  // Training: three models on the train part, target diagnosis.
  for (const alg of ALGORITHMS) {
    await page.getByTestId("nav-train").click();
    await page.getByTestId("model-tab-create").click();
    await page.getByTestId("train-algorithm").selectOption(alg);
    await page.getByTestId("model-tab-config").click();
    const train = await page.locator('[data-testid="train-dataset"] option').filter({ hasText: "— train" }).first().getAttribute("value");
    await page.getByTestId("train-dataset").selectOption(train!);
    const diag = await page.locator('[data-testid="train-target"] option').filter({ hasText: "diagnosis" }).first().getAttribute("value");
    await page.getByTestId("train-target").selectOption(diag!);
    await save(page, "train-save-config", `${alg}_training-config`);
    await page.getByTestId("train-fit").click();
    await expect(page.getByTestId("train-metrics")).toBeVisible({ timeout: 120_000 });
    await save(page, "train-export-model", `${alg}_model`);
    await save(page, "train-export-outputs", `${alg}_outputs`);
    await save(page, "train-export-metrics-json", `${alg}_metrics`);
    await save(page, "train-export-metrics-csv", `${alg}_metrics`);
  }

  // Predict (Step 10, D T2): the three models on the validation part, each model's predictions CSV.
  await page.evaluate(() => (location.hash = "#/predict"));
  await expect(page.getByTestId("predict-page")).toBeVisible();
  const validation = await page.locator('[data-testid="predict-dataset"] option').filter({ hasText: "— validation" }).first().getAttribute("value");
  await page.getByTestId("predict-dataset").selectOption(validation!);
  for (const label of ["Logistic regression", "Random forest", "Neural network"]) {
    const v = await page.locator('[data-testid="predict-add-session"] option').filter({ hasText: label }).first().getAttribute("value");
    await page.getByTestId("predict-add-session").selectOption(v!);
  }
  await expect(page.getByTestId("predict-model-2")).toBeVisible();
  await page.getByTestId("predict-run").click();
  await expect(page.getByTestId("predict-download-2")).toBeVisible({ timeout: 60_000 });
  for (const [i, alg] of ALGORITHMS.entries()) await save(page, `predict-download-${i}`, `${alg}_predictions`);

  // Step 0, N1 (Tests Completeness Scan): the raw file, as imported (not the processed part), predicted by the
  // same models. The preprocessing saved in each model is replayed on the raw rows, so every validation row
  // gets exactly the prediction it got as a processed row (the past bug: it was not replayed).
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-raw-"));
  const raw = await page.locator('[data-testid="predict-dataset"] option').filter({ hasNotText: "—" }).filter({ hasText: "breast-cancer-dataset" }).first().getAttribute("value");
  await page.getByTestId("predict-dataset").selectOption(raw!);
  await page.getByTestId("predict-run").click();
  await expect(page.getByTestId("predict-download-2")).toBeVisible({ timeout: 60_000 });
  const rows = (text: string) => new Map(text.trim().split("\n").slice(1).map((l) => l.split(",")).map((c) => [c[0]!, c.slice(1, 4)]));
  for (const [i, alg] of ALGORITHMS.entries()) {
    const [d] = await Promise.all([page.waitForEvent("download"), page.getByTestId(`predict-download-${i}`).click()]);
    const file = path.join(tmp, `${alg}_raw.csv`);
    await d.saveAs(file);
    const onRaw = rows(fs.readFileSync(file, "utf8"));
    const onPart = rows(fs.readFileSync(path.join(out, `${alg}_predictions.csv`), "utf8"));
    expect(onRaw.size, `${alg}: every raw row predicted`).toBe(569);
    for (const [id, v] of onPart) expect(onRaw.get(id), `${alg}, row ${id}: raw row = processed row`).toEqual(v);
  }

  // Step 0, N2: the logistic regression's probabilities, recomputed by scikit-learn from the raw file (scaler
  // learned on the training rows only). The website must agree with the right chain, and be clearly farther
  // from the wrong ones (scaler learned on every row, no scaling).
  const lr = rows(fs.readFileSync(path.join(out, "logistic_regression_predictions.csv"), "utf8"));
  const ids = [...lr.keys()];
  const chain = runReference<{ right: number; allRows: number; noScaling: number; classesEqual: boolean }>("e2e/website_chain.py", {
    raw: tutorial,
    validation: ids.map((id) => Number(id.slice(1)) - 1), // row ids count from 1 (r000000001 is the first row)
    heldOut: ((JSON.parse(fs.readFileSync(path.join(out, "logistic_regression_outputs.json"), "utf8")) as { sets: unknown }).sets as Array<{ name: string; rowIds: string[] }>).find((x) => x.name === "test")!.rowIds.map((id) => Number(id.slice(1)) - 1),
    proba: ids.map((id) => Number(lr.get(id)![2])),
  });
  expect(chain.classesEqual, "predicted classes = scikit-learn").toBe(true);
  // The website stops at its default tolerance (1e-4, 100 iterations); the reference is the exact optimum: 9e-4 apart.
  expect(chain.right, "probabilities = scikit-learn, to the website's default tolerance").toBeLessThan(2e-3);
  expect(chain.noScaling, "without the scaling: far off").toBeGreaterThan(10 * chain.right);
  expect(chain.allRows, "the scaler learned on the training rows only (learning on every row is 30 × farther)").toBeGreaterThan(10 * chain.right);
  fs.rmSync(tmp, { recursive: true, force: true });

  // What was written, and what each file says it is.
  const json = (f: string) => JSON.parse(fs.readFileSync(path.join(out, f), "utf8")) as Record<string, unknown>;
  expect(json(path.basename(script)).kind).toBe("spinoml-script");
  for (const part of ["train", "validation"]) expect(fs.readFileSync(path.join(out, `breast-cancer-dataset_${part}.csv`), "utf8").split("\n")[0]).toMatch(/^diagnosis,radius_mean,/);
  for (const alg of ALGORITHMS) {
    const model = json(`${alg}_model.json`);
    expect(model.format).toBe("spinoml-model");
    expect((model.details as { fittedPipeline: unknown }).fittedPipeline).toBeTruthy();
    expect(json(`${alg}_outputs.json`).format).toBe("spinoml-model-outputs");
    expect(json(`${alg}_metrics.json`).format).toBe("spinoml-metrics-report");
    expect(json(`${alg}_training-config.json`).format).toBe("spinoml-training-config");
    expect(fs.existsSync(path.join(out, `${alg}_metrics.csv`))).toBe(true);
    expect(fs.readFileSync(path.join(out, `${alg}_predictions.csv`), "utf8").split("\n")[0]).toMatch(/^row_id,prediction,proba_B,proba_M,/);
  }
  expect(external).toEqual([]);
  if (!write) fs.rmSync(out, { recursive: true, force: true });
  await ctx.close();
});
