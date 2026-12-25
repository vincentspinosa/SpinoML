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
import { getAlgorithm, isClassificationTask, listAlgorithms, resolveAlgorithmParams, type AlgorithmSpec } from "../../src/models/registry";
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

/**
 * Step 0 (Tests Completeness Scan), G7: a row to predict with a missing cell. With an imputing step in the
 * model (the cases above: the raw rows have gaps in x1), it is imputed by the saved step. Without one, it is
 * refused clearly, never predicted with a 0 or a NaN: the same rule as training (src/training/matrix.ts).
 */
describe("a missing cell in the rows to predict, without an imputing step (G7)", () => {
  for (const a of algorithms.filter((x) => x.supports.predictsNewData)) {
    const kind = kindOf(a);
    it(`${a.id}: refused with the column named`, async () => {
      const tutorial = await load(fs.readFileSync(path.join(root, "src/assets/breast-cancer-dataset.csv"), "utf8"), "tutorial");
      const numeric = await load(numericCsv(80), "numeric");
      const ds = kind === "classification" ? tutorial : numeric;
      const roles = kind === "classification" ? rolesFor(tutorial, "diagnosis", []) : kind === "regression" ? rolesFor(numeric, "y", []) : rolesFor(numeric, null, ["y"]);
      const { file } = await roundTrip(a, kind, ds, roles);
      const text = kind === "classification" ? fs.readFileSync(path.join(root, "src/assets/breast-cancer-dataset.csv"), "utf8") : numericCsv(80);
      const lines = text.trim().split("\n");
      const header = lines[0]!.split(",").map((h) => h.replace(/"/g, ""));
      const col = kind === "classification" ? header.findIndex((h) => h !== "id" && h !== "diagnosis") : 1;
      const cells = lines[2]!.split(",");
      cells[col] = "";
      lines[2] = cells.join(",");
      const holed = await load(lines.join("\n") + "\n", "holed");
      await expect(predictNewData(ex, file, holed, { metrics: false })).rejects.toThrow(new RegExp(`missing.*${header[col]}|${header[col]}.*missing`, "i"));
    });
  }
});

/**
 * Step 0 (Tests Completeness Scan), G8 for the models: each active parameter of each algorithm, changed from
 * its default to another valid value, changes the fitted model's outputs on a small dataset. A parameter that
 * legitimately has no effect here is listed with the reason; any other one was accepted and dropped.
 */
describe("every model parameter reaches the fit (G8)", () => {
  /** Parameters with no effect on this dataset, and why (each reason was checked). */
  const NO_EFFECT_HERE: Record<string, string> = {
    "linear_regression.inference": "only adds the inference table; the predictions are the same",
    "linear_regression.confidenceLevel": "only changes the inference table's intervals",
    "ridge.alphaSelection": "leave-one-out picks α = 1 among the default α 0.1, 1, 10: the default fixed α",
    "lasso.tol": "converged: a looser tolerance stops at the same solution", "lasso.maxIter": "converged before the limit", "lasso.seed": "used only with selection = random",
    "elastic_net.tol": "converged: a looser tolerance stops at the same solution", "elastic_net.maxIter": "converged before the limit", "elastic_net.seed": "used only with selection = random",
    "logistic_regression.multiClass": "a binary target: one-vs-rest and multinomial are the same model", "logistic_regression.maxIter": "converged before the limit",
    "svc.shrinking": "a speed heuristic of the solver: the same optimum", "svc.decisionFunctionShape": "a binary target: one-vs-rest and one-vs-one are the same decision", "svc.seed": "used only by Platt scaling (probability = true)",
    "svr.shrinking": "a speed heuristic of the solver: the same optimum", "svr.seed": "no random step in the default solver",
    "knn_regressor.metric": "the default Minkowski distance with p = 2 is the Euclidean distance", "knn_regressor.algorithm": "kd-tree and brute force find the same neighbours (exact search)",
    "knn_classifier.metric": "the default Minkowski distance with p = 2 is the Euclidean distance", "knn_classifier.algorithm": "kd-tree and brute force find the same neighbours (exact search)",
    "decision_tree_regressor.seed": "no random step with every feature and the best splitter",
    "decision_tree_classifier.classWeight": "a full-depth tree ends in pure leaves: weights change neither the splits here nor the leaf classes",
    "decision_tree_classifier.seed": "no random step with every feature and the best splitter",
    "random_forest_regressor.oobScore": "only computes the out-of-bag score", "random_forest_classifier.oobScore": "only computes the out-of-bag score",
    "gradient_boosting_regressor.validationFraction": "used only with early stopping (n_iter_no_change)", "gradient_boosting_regressor.tol": "used only with early stopping", "gradient_boosting_regressor.seed": "no random step with subsample 1 and every feature",
    "gradient_boosting_classifier.validationFraction": "used only with early stopping (n_iter_no_change)", "gradient_boosting_classifier.tol": "used only with early stopping", "gradient_boosting_classifier.seed": "no random step with subsample 1 and every feature",
    "mlp.alphaDropout": "used only with SELU and a dropout above 0", "mlp.optimizer": "AdamW with the default weight decay 0 is Adam", "mlp.warmupStartFactor": "used only with warm-up epochs above 0",
    "mlp.classificationLoss": "a classification setting (the MLP is a regressor here)", "mlp.labelSmoothing": "a classification setting", "mlp.classWeight": "a classification setting", "mlp.threshold": "a classification setting",
    "kmeans.nInit": "every start reaches the same partition of these data", "kmeans.maxIter": "converged before the limit", "kmeans.tol": "converged: the same partition",
    "agglomerative.cophenetic": "only computes the cophenetic correlation", "agglomerative.connectivity": "the nearest-neighbour graph keeps the same two clusters on these data",
    "gaussian_mixture.tol": "converged: the same labels", "gaussian_mixture.maxIter": "converged before the limit", "gaussian_mixture.nInit": "every start reaches the same mixture on these data",
  };
  /** Base settings where the factory ones make every variant trivial on these data (DBSCAN: every row noise at ε 0.5). */
  const BASE: Record<string, Record<string, unknown>> = { dbscan: { eps: 1.2 } };
  const n = 60;
  const X: number[] = [];
  const yr: number[] = [];
  const yc: number[] = [];
  // Noisy targets (a deterministic 20 % of the classes flipped), and the outputs read on new rows (Xnew), so
  // that a setting which changes the fit is seen even where every variant fits the training rows exactly.
  const Xnew: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.sin(i * 0.37) * 3, b = Math.cos(i * 0.11) * 2, c = ((i * 7) % 13) / 4;
    X.push(a, b, c);
    yr.push(2 * a - b + 0.5 * c * c + Math.cos(i * 0.9) * 2);
    yc.push((a + 0.3 * b > 0.2 ? 1 : 0) ^ ((i * 37) % 10 < 2 ? 1 : 0));
    Xnew.push(Math.sin(i * 0.53 + 1) * 3.5, Math.cos(i * 0.29 + 2) * 2.5, ((i * 11) % 17) / 4);
  }
  function other(p: import("../../src/core/params").ParamSpec): unknown {
    const d = p.default as unknown;
    if (p.type === "bool") return !d;
    if (p.type === "enum") return (p.choices ?? []).find((c) => c !== d) ?? null;
    if (p.type === "seed") return d === "0" || d === 0 ? "7" : "0";
    if (p.type === "number" || p.type === "int") {
      const base = typeof d === "number" ? d : p.min !== undefined ? p.min + 1 : 1;
      const ok = (v: number) => (p.type !== "int" || Number.isInteger(v)) && (p.min === undefined || (p.exclusiveMin ? v > p.min : v >= p.min)) && (p.max === undefined || (p.exclusiveMax ? v < p.max : v <= p.max)) && v !== d;
      return [base * 2, base + 1, base / 2, base - 1, p.min, p.max].find((v) => typeof v === "number" && ok(v)) ?? null;
    }
    return null;
  }
  for (const a of listAlgorithms()) {
    it(`${a.id}`, () => {
      const task = a.family === "classification" ? "binary" : a.family === "regression" ? "regression" : a.family === "clustering" ? "clustering" : a.family === "anomaly" ? "anomaly" : "decomposition";
      const input = { X, nFeatures: 3, nRows: n, task, ...(task === "binary" ? { y: yc, nClasses: 2 } : task === "regression" ? { y: yr } : {}) } as never;
      const defaults = resolveAlgorithmParams(a, BASE[a.id] ?? {});
      const outputs = (params: Record<string, unknown>) => {
        const fit = a.fit(ex, input, params as never);
        const o = a.supports.predictsNewData ? a.predict(ex, fit.state, Xnew) : fit.trainOutput!;
        return JSON.stringify(o, (_, v) => (typeof v === "bigint" ? String(v) : v));
      };
      const base = outputs(defaults);
      const noEffect: string[] = [];
      for (const p of a.params) {
        if (p.dependsOn && !p.dependsOn.values.includes(defaults[p.dependsOn.name] as never)) continue;
        // G6: a seed other than the default is also tried at 0, which must not be replaced by the default seed.
        const zero = /seed/i.test(p.name) && p.default !== 0 && p.default !== "0" ? [p.type === "seed" ? "0" : 0] : [];
        for (const v of [other(p), ...zero]) {
          if (v === null || v === undefined) continue;
          let changed: string;
          try {
            changed = outputs(resolveAlgorithmParams(a, { ...defaults, [p.name]: v }));
          } catch {
            continue; // refused for this dataset: an effect
          }
          if (changed === base && !NO_EFFECT_HERE[`${a.id}.${p.name}`]) noEffect.push(`${a.id}.${p.name} = ${JSON.stringify(v)}`);
        }
      }
      expect(noEffect, "parameters with no effect (dropped, or to be listed in NO_EFFECT_HERE with the reason)").toEqual([]);
    }, 300_000);
  }
});
