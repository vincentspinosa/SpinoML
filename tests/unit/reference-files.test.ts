/**
 * The reference files (tests/fixtures/files/) read with the core's own readers, and the models
 * predict: on the raw tutorial rows (preprocessing kept in the model, replayed) exactly as
 * on the processed validation rows (preprocessing skipped).
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { importCsvBytes } from "../../src/preprocessing/import/import-file";
import { parseScript } from "../../src/pipeline/serialize";
import { runPipeline } from "../../src/pipeline/executor";
import { defaultRoles } from "../../src/dataset/roles";
import { placeSplit } from "../../src/workflow/script-output";
import { outputFromFile, type ScriptFile } from "../../src/workflow/script-file";
import { readArtifact } from "../../src/registry/formats";
import { parseModelFile } from "../../src/models/bundle";
import { predictNewData } from "../../src/predictions/predict";
import type { CanonicalDataset } from "../../src/dataset/types";
import "../../src/models/specs";
import "../../src/metrics/specs";
import type { FittedPipeline } from "../../src/pipeline/fitted";
import "../../src/pipeline/ops";

/** The predictions, without the metrics nor the search for unusual rows. */
const ONLY = { metrics: false, extrapolation: false } as const;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const dir = path.join(root, "tests/fixtures/files");
const text = (f: string) => fs.readFileSync(path.join(dir, f), "utf8");
const ALGORITHMS = ["logistic_regression", "random_forest_classifier", "mlp"] as const;
let ex: EngineExports;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
});

async function load(file: string, id: string): Promise<CanonicalDataset> {
  const r = await importCsvBytes(fs.readFileSync(file), {}, { datasetId: id, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
  if (!r.ok) throw new Error(r.errors.join("; "));
  return r.commit.dataset;
}

describe("the reference files", () => {
  it("the script reads back", () => {
    const p = parseScript(text("script.json"));
    expect(p.steps.map((s) => s.opId)).toEqual(["drop_columns", "scale_minmax"]);
    expect(readArtifact(text("script.json"), ["script"]).type).toBe("script");
  });

  for (const alg of ALGORITHMS) {
    it(`${alg}: model, outputs, metrics and training configuration read back; the model predicts in Node`, async () => {
      expect(readArtifact(text(`${alg}_model.json`), ["training"]).items[0]!.format).toBe("spinoml-model");
      expect(readArtifact(text(`${alg}_outputs.json`), ["training"]).items[0]!.format).toBe("spinoml-model-outputs");
      expect(readArtifact(text(`${alg}_metrics.json`), ["training"]).items[0]!.format).toBe("spinoml-metrics-report");
      expect(readArtifact(text(`${alg}_training-config.json`), ["trainingConfig"]).type).toBe("trainingConfig");
      expect(text(`${alg}_metrics.csv`).length).toBeGreaterThan(0);

      const file = await parseModelFile(text(`${alg}_model.json`), `${alg}_model.json`);
      expect(file.details?.fittedPipeline).toBeTruthy();
      const raw = await load(path.join(root, "src/assets/breast-cancer-dataset.csv"), "raw");
      const onRaw = await predictNewData(ex, file, raw, ONLY);
      expect(onRaw.predictions.length).toBe(raw.rowIds.length);
      // The exported script, replayed in Node on the same rows, then the model without its kept preprocessing.
      // (The split of the output goes before the first learning step.)
      const idOf = (n: string) => raw.columns.find((c) => c.meta.name === n)?.meta.id;
      const placed = placeSplit(parseScript(text("script.json")), outputFromFile(JSON.parse(text("script.json")) as ScriptFile, idOf), null);
      const run = await runPipeline(ex, raw, defaultRoles(raw), placed.pipeline, { keepStepOutputs: false });
      // The same fitted values (the source fingerprint names the dataset as imported, so it differs).
      const { features, ...kept } = file.details!.fittedPipeline!;
      // What the training saw in a column (its deciles, its range) is in the file only for those that the model reads: not for the id.
      const plain = (f: FittedPipeline) => ({ ...f, sourceFingerprint: null, inputSchema: f.inputSchema.map(({ deciles: _d, missing: _m, ...c }) => c), outputColumns: f.outputColumns.map(({ range: _r, ...c }) => c) });
      expect(plain(run.fitted)).toEqual(plain(kept as unknown as FittedPipeline));
      const seen = (kept as unknown as FittedPipeline).inputSchema;
      expect(seen.find((c) => c.name === "radius_mean")!.deciles).toEqual(run.fitted.inputSchema.find((c) => c.name === "radius_mean")!.deciles);
      expect(seen.find((c) => c.name === "id")!.deciles).toBeUndefined();
      expect(features).toEqual(file.featureNames);
      const onReplayed = await predictNewData(ex, { ...file, details: { ...file.details!, fittedPipeline: null } }, run.output, ONLY);
      const at = new Map(onReplayed.rowIds.map((id, i) => [id, onReplayed.predictions[i]]));
      expect(onRaw.rowIds.map((id) => at.get(id))).toEqual(onRaw.predictions);
      // The processed validation part predicts without preprocessing.
      const validation = await load(path.join(dir, "breast-cancer-dataset_validation.csv"), "validation");
      const onValidation = await predictNewData(ex, { ...file, details: { ...file.details!, fittedPipeline: null } }, validation, ONLY);
      expect(onValidation.predictions.every((v) => v === "B" || v === "M")).toBe(true);
    });
  }
});
