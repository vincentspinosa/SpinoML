/**
 * Model JSON sufficiency (SDK Implementation, Step 3 A — release blocker): for every registered
 * algorithm (24 + the 2 baselines), a model trained with the factory settings, written as a model
 * file, read back and asked to predict gives exactly the held-out predictions of its training run.
 * Algorithms that cannot predict new rows (DBSCAN, agglomerative) refuse, as designed.
 * The same holds when preprocessing travels with the model: run inside the training (the
 * experiment's `pipeline`), or kept from the Preprocessing run that made the training data.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { importCsvBytes } from "../../src/preprocessing/import/import-file";
import { getAlgorithm, isClassificationTask, listAlgorithms, type AlgorithmSpec } from "../../src/models/registry";
import { runExperiment, type EvaluationProtocol, type ExperimentResult } from "../../src/evaluation/protocol";
import { buildModelFileV2, predictWithModelFile, type ModelPrediction } from "../../src/evaluation/model-file";
import { modelJsonText } from "../../src/registry/formats";
import { predictNewData } from "../../src/predictions/predict";
import { parseModelFile } from "../../src/models/bundle";
import { makeStep, newScript } from "../../src/pipeline/serialize";
import { runPipeline } from "../../src/pipeline/executor";
import { defaultRoles, type Role, type RoleMap } from "../../src/workspace/roles";
import type { CanonicalDataset } from "../../src/dataset/types";
import { labelOf } from "../../src/app-core/training-files";
import { subsetRows } from "../../src/app-core/script-run";
import "../../src/models/specs";
import "../../src/metrics/specs";
import "../../src/pipeline/ops";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
});

async function load(text: string, id: string): Promise<CanonicalDataset> {
  const r = await importCsvBytes(new TextEncoder().encode(text), {}, { datasetId: id, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
  if (!r.ok) throw new Error(r.errors.join("; "));
  return r.commit.dataset;
}

/** Numeric data (regression, clustering, anomaly, decomposition). */
function numericCsv(n: number): string {
  const lines = ["x1,x2,x3,x4,y"];
  for (let i = 0; i < n; i++) {
    const x1 = Math.sin(i * 0.37) * 3 + (i % 5) * 0.2;
    const x2 = Math.cos(i * 0.11) * 2;
    const x3 = ((i * 7) % 13) / 4;
    const x4 = (i % 2) * 1.5 + Math.sin(i) * 0.3;
    const y = 2 * x1 - x2 + 0.5 * x3 + Math.cos(i * 0.9) * 0.4;
    lines.push([x1, x2, x3, x4, y].map((v) => v.toFixed(4)).join(","));
  }
  return lines.join("\n") + "\n";
}

/** Raw data for the preprocessing cases: an ID, missing values, a text column, both targets. */
function rawCsv(n: number): string {
  const cities = ["Paris", "Lyon", "Nice"];
  const lines = ["id,x1,x2,city,y,label"];
  for (let i = 0; i < n; i++) {
    const x1 = i % 9 === 4 ? "" : (Math.sin(i * 0.7) * 10 + 50).toFixed(3);
    const x2 = (Math.cos(i * 0.3) * 3).toFixed(3);
    const city = cities[i % 3]!;
    const y = Number(x1 || 50) * 0.5 - Number(x2) * 2 + (city === "Lyon" ? 4 : 0) + Math.sin(i);
    lines.push([`P${1000 + i}`, x1, x2, city, y.toFixed(3), y > 23 ? "high" : "low"].join(","));
  }
  return lines.join("\n") + "\n";
}

type Kind = "regression" | "classification" | "unsupervised";
const kindOf = (a: AlgorithmSpec): Kind => (!a.needsTarget ? "unsupervised" : a.family === "classification" ? "classification" : "regression");

/** Roles: the target, the other columns as features (except the other target and the ID). */
function rolesFor(ds: CanonicalDataset, target: string | null, drop: readonly string[]): RoleMap {
  const base = defaultRoles(ds);
  const out: Record<string, Role> = {};
  for (const c of ds.columns) out[c.meta.id] = c.meta.name === target ? "target" : drop.includes(c.meta.name) ? "exclude" : (base[c.meta.id] ?? "feature");
  return out;
}

const protocolFor = (a: AlgorithmSpec, kind: Kind): EvaluationProtocol =>
  !a.supports.predictsNewData ? { kind: "none", seed: "0" } : { kind: "holdout", test: 0.25, shuffle: true, stratify: kind === "classification", seed: "0" };

/** The held-out predictions of the run, as the model file reports them (labels for classes). */
function heldOut(r: ExperimentResult): { rowIds: string[]; predictions: unknown[]; proba?: number[]; scores?: number[]; components?: number[] } {
  const e = r.splits[0]!.evals.find((x) => x.name === "test") ?? r.splits[0]!.evals[0]!;
  const cls = isClassificationTask(r.task) && !!r.labels;
  const cast = (v: string) => (r.labelType === "number" ? Number(v) : r.labelType === "boolean" ? v === "true" : v);
  return {
    rowIds: e.rowIds,
    predictions: cls ? e.predictions.map((v) => cast(labelOf(r, v))) : e.predictions,
    ...(e.proba ? { proba: e.proba } : {}),
    ...(e.scores ? { scores: e.scores } : {}),
    ...(e.components ? { components: e.components } : {}),
  };
}

/** The model file's predictions on the held-out rows (picked by row id from a prediction on all rows). */
function pick(p: ModelPrediction, rowIds: readonly string[]) {
  const at = new Map(p.rowIds.map((id, i) => [id, i]));
  const idx = rowIds.map((id) => at.get(id)!);
  const width = (all: number[] | undefined) => (all && p.rowIds.length ? all.length / p.rowIds.length : 0);
  const rows = (all: number[] | undefined) => {
    const w = width(all);
    return all ? idx.flatMap((i) => all.slice(i * w, (i + 1) * w)) : undefined;
  };
  return { predictions: idx.map((i) => p.predictions[i]), proba: rows(p.proba), scores: rows(p.scores), components: rows(p.components) };
}

const report: string[] = [];

async function roundTrip(a: AlgorithmSpec, kind: Kind, ds: CanonicalDataset, roles: RoleMap, opts: { pipeline?: ReturnType<typeof newScript> } = {}) {
  const r = await runExperiment(ex, { dataset: ds, roles, ...(opts.pipeline ? { pipeline: opts.pipeline } : {}) }, { algorithmId: a.id, task: kind === "unsupervised" ? "auto" : kind, protocol: protocolFor(a, kind), baselines: false });
  const text = modelJsonText(await buildModelFileV2(r));
  const file = await parseModelFile(text, "model.json");
  return { r, file, text };
}

const algorithms = listAlgorithms({ includeBaselines: true });

describe("model files are sufficient to predict (factory settings)", () => {
  it("covers 24 algorithms and the 2 baselines", () => {
    expect(listAlgorithms().length).toBe(24);
    expect(algorithms.length).toBe(26);
  });

  const cases: Array<[string, Kind]> = algorithms.flatMap((a): Array<[string, Kind]> => (a.id === "mlp" ? [["mlp", "regression"], ["mlp", "classification"]] : [[a.id, kindOf(a)]]));
  for (const [id, kind] of cases) {
    it(`${id} (${kind}): train → model file → read back → same held-out predictions`, async () => {
      const a = getAlgorithm(id);
      const tutorial = await load(fs.readFileSync(path.join(root, "src/assets/breast-cancer-dataset.csv"), "utf8"), "tutorial");
      const numeric = await load(numericCsv(120), "numeric");
      const ds = kind === "classification" ? tutorial : numeric;
      const roles = kind === "classification" ? rolesFor(tutorial, "diagnosis", []) : kind === "regression" ? rolesFor(numeric, "y", []) : rolesFor(numeric, null, ["y"]);
      const { r, file, text } = await roundTrip(a, kind, ds, roles);
      if (!a.supports.predictsNewData) {
        await expect(predictWithModelFile(ex, file, ds)).rejects.toThrow(/no prediction for new rows/);
        report.push(`${id}: ${text.length} bytes; refuses new rows (by design)`);
        return;
      }
      const want = heldOut(r);
      const got = pick(await predictWithModelFile(ex, file, ds), want.rowIds);
      expect(got.predictions).toEqual(want.predictions);
      if (want.proba) expect(got.proba).toEqual(want.proba);
      if (want.scores) expect(got.scores).toEqual(want.scores);
      if (want.components) expect(got.components).toEqual(want.components);
      // The Predict page's path (and the SDK's) gives the same outputs.
      const np = await predictNewData(ex, file, ds, { metrics: false });
      const viaPredict = pick({ ...np, warnings: [], embeddedPreprocessing: false } as ModelPrediction, want.rowIds);
      expect(viaPredict.predictions).toEqual(want.predictions);
      if (want.proba) expect(viaPredict.proba).toEqual(want.proba);
      if (want.scores) expect(viaPredict.scores).toEqual(want.scores);
      if (want.components) expect(viaPredict.components).toEqual(want.components);
      const kept = [isClassificationTask(r.task) ? "classLabels" : null, want.proba ? "proba" : null, want.scores ? "scores" : null, want.components ? "components" : null].filter(Boolean);
      report.push(`${id} (${kind}): ${text.length} bytes; ${want.rowIds.length} held-out rows equal${kept.length ? `; ${kept.join(", ")} equal` : ""}`);
    });
  }

  it("prints the sufficiency table", () => {
    console.log(`Model files (factory settings):\n  ${report.join("\n  ")}`);
    expect(report.length).toBe(cases.length);
  });
});

describe("preprocessing travels with the model", () => {
  /** Imputation, one-hot encoding and scaling: steps that learn from the data. */
  function prepScript(ds: CanonicalDataset) {
    const idOf = (n: string) => ds.columns.find((c) => c.meta.name === n)!.meta.id;
    const p = newScript("Prepare");
    p.steps.push(makeStep("impute_simple", [idOf("x1")], { strategy: "median" }));
    p.steps.push(makeStep("one_hot", [idOf("city")]));
    p.steps.push(makeStep("scale_standard", [idOf("x1"), idOf("x2")]));
    return p;
  }

  for (const a of algorithms.filter((x) => x.supports.predictsNewData)) {
    const kind = kindOf(a);
    it(`${a.id}: the script run inside training is kept, and replayed on raw rows`, async () => {
      const raw = await load(rawCsv(90), "raw");
      const roles = kind === "classification" ? rolesFor(raw, "label", ["y"]) : kind === "regression" ? rolesFor(raw, "y", ["label"]) : rolesFor(raw, null, ["y", "label"]);
      const { r, file } = await roundTrip(a, kind, raw, roles, { pipeline: prepScript(raw) });
      expect(file.details?.fittedPipeline).toBeTruthy();
      const want = heldOut(r);
      const got = pick(await predictWithModelFile(ex, file, raw), want.rowIds);
      expect(got.predictions).toEqual(want.predictions);
      if (want.proba) expect(got.proba).toEqual(want.proba);
    });
  }

  it("kept from the Preprocessing run that made the training data: raw rows give the processed rows' predictions", async () => {
    const raw = await load(rawCsv(120), "raw");
    const p = prepScript(raw);
    p.steps.unshift(makeStep("split_train_test", [], { test: 0.25 }));
    const run = await runPipeline(ex, raw, rolesFor(raw, "y", ["label"]), p, { keepStepOutputs: false });
    const train = await subsetRows(run.output, run.partitions!.rowIds.train!, "raw-train");
    const test = await subsetRows(run.output, run.partitions!.rowIds.test!, "raw-test");
    for (const id of ["linear_regression", "random_forest_regressor", "knn_regressor", "mlp"]) {
      const a = getAlgorithm(id);
      const r = await runExperiment(ex, { dataset: train, roles: run.roles }, { algorithmId: id, task: "regression", protocol: { kind: "none", seed: "0" }, baselines: false });
      const file = await parseModelFile(modelJsonText(await buildModelFileV2(r, { fittedPipeline: run.fitted })), "model.json");
      const noPrep = { ...file, details: { ...file.details!, fittedPipeline: null } };
      const onProcessed = await predictWithModelFile(ex, noPrep, test);
      const onRaw = pick(await predictWithModelFile(ex, file, raw), onProcessed.rowIds);
      expect(onRaw.predictions, a.label).toEqual(onProcessed.predictions);
    }
  });
});
