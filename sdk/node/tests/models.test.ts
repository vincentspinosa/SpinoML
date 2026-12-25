/**
 * Models (SDK Implementation, Step 8 A, B, E, F): the classes and their parameters as the engine
 * receives them (Appendix A), configuration files, model files and the training's files, foreign
 * export, and the hyperparameter search against a direct `runSearch`.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { buildExperimentCore, experimentRolesCore, isPausable } from "../../../src/app-core/training";
import { taskInForce } from "../../../src/app-core/preflight";
import { modelConfigFileCore } from "../../../src/app-core/training-files";
import { defaultsOf, isActive, validateParams, type ParamSpec } from "../../../src/core/params";
import type { EngineExports } from "../../../src/engine/types";
import { foreignPayloadToJson, buildLinearForeignPayload } from "../../../src/export/foreign";
import { getAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../../src/models/registry";
import { readArtifact } from "../../../src/registry/formats";
import { runSearch, type SearchConfig } from "../../../src/search/experiment-search";
import { Dataset } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import * as M from "../src/models/index";
import { Model, TrainedModel, TrainingResult } from "../src/models/index";
import { engineParamsOf, givenParamsOf } from "../src/models/model";
import { CancelledError, ModelFormatError, OptionError, UnsupportedFormatError, UnsupportedOperationError } from "../src/internal/errors";
import { algorithmNames } from "../src/internal/names";
import { sha256Hex } from "../src/runtime/fs";
import { SpinoML, workerPool } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

let ex: EngineExports;
let data: Dataset;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  const lines = ["x1,x2,x3,yreg,ycls"];
  for (let i = 0; i < 60; i++) {
    const x1 = Math.sin(i * 0.37) * 3;
    const x2 = Math.cos(i * 0.11) * 2;
    const x3 = ((i * 7) % 13) / 4;
    lines.push([x1.toFixed(4), x2.toFixed(4), x3.toFixed(4), (2 * x1 - x2 + 0.5 * x3 + Math.cos(i * 0.9) * 0.4).toFixed(4), x1 + 0.3 * x2 > 0 ? "yes" : "no"].join(","));
  }
  data = await Dataset.fromText(`${lines.join("\n")}\n`, { name: "m.csv" });
});
afterAll(() => SpinoML.close());
const dir = tmpDir("models");
const fixtures = path.join(repoRoot, "tests/fixtures/sdk");
const ALGS = listAlgorithms({ includeBaselines: true });
const CLASSES = Object.entries(M).filter(([, v]) => typeof v === "function" && (v as { prototype?: unknown }).prototype instanceof Model) as Array<[string, new (p?: Record<string, unknown>) => Model]>;

/** The target and features a test training uses for an algorithm. */
function setup(id: string): { target: string | null; features: { include: string[] } } {
  const a = getAlgorithm(id);
  return { target: !a.needsTarget ? null : a.family === "regression" ? "yreg" : "ycls", features: { include: ["x1", "x2", "x3"] } };
}

/** Records the jobs given to the pool instead of running them. */
async function captured<T>(fn: () => PromiseLike<T>): Promise<{ kind: string; payload: { input: unknown; config: { params?: Record<string, unknown> } & Record<string, unknown> } }> {
  const pool = workerPool();
  const orig = pool.submit.bind(pool);
  let rec: { kind: string; payload: unknown } | null = null;
  pool.submit = ((kind: string, payload: unknown) => {
    rec = { kind, payload };
    return { promise: Promise.reject(new CancelledError("captured")), cancel() {} };
  }) as typeof pool.submit;
  try {
    await Promise.resolve(fn()).then(
      () => undefined,
      () => undefined,
    );
  } finally {
    pool.submit = orig;
  }
  if (!rec) throw new Error("no job submitted");
  return rec as never;
}

/** A valid value different from the default (null when none could be found). */
function otherValue(s: ParamSpec, specs: readonly ParamSpec[], deps: Record<string, unknown> = activating(s, specs)): unknown {
  const d = s.default;
  const cands: unknown[] = [];
  if (s.type === "bool") cands.push(!d);
  else if (s.type === "enum") cands.push(...(s.choices ?? []).filter((c) => c !== d));
  else if (s.type === "int") {
    const n = typeof d === "number" ? d : (s.min ?? 1);
    cands.push(n + 1, n + 2, n - 1, s.min, s.max, (s.min ?? 0) + 1);
  } else if (s.type === "number") {
    const n = typeof d === "number" ? d : (s.min ?? 0.5);
    cands.push(n * 0.5, n * 2, n + 0.1, n - 0.1, n === 0 ? 0.25 : n * 0.9, s.min !== undefined && s.max !== undefined ? (s.min + s.max) / 2 : undefined, s.max, 0.3);
  } else if (s.type === "seed") cands.push(7n, "7", 7);
  else if (s.type === "list") cands.push(s.items === "string" ? ["a"] : Array.isArray(d) && d.length ? [...(d as number[]).map((x) => x + 1)] : [2, 3], [16, 8], [0.5, 5]);
  else if (s.type === "string") cands.push("x", "abc");
  if (s.nullable && d !== null) cands.push(null);
  for (const c of cands) {
    if (c === undefined || (typeof c === "number" && !Number.isFinite(c))) continue;
    if (JSON.stringify(c, (_k, v) => (typeof v === "bigint" ? v.toString() : v)) === JSON.stringify(d, (_k, v) => (typeof v === "bigint" ? v.toString() : v))) continue;
    if (!validateParams(specs, { ...defaultsOf(specs), ...deps, [s.name]: c }).length) return c;
  }
  return null;
}

/** The parameters needed so `s` applies (its dependsOn chain set to a value that activates it). */
function activating(s: ParamSpec, specs: readonly ParamSpec[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  let cur: ParamSpec | undefined = s;
  for (let k = 0; cur?.dependsOn && k < 4; k++) {
    const dep: { name: string; values: readonly unknown[] } = cur.dependsOn;
    const eff = { ...defaultsOf(specs), ...out };
    if (!dep.values.includes(eff[dep.name])) out[dep.name] = dep.values[0];
    cur = specs.find((x) => x.name === dep.name);
  }
  return out;
}

const sdk = (id: string, engine: Record<string, unknown>) => Object.fromEntries(Object.entries(engine).map(([k, v]) => [algorithmNames(id).toSdk[k] ?? k, v]));

describe("Model classes (A)", () => {
  it("26 classes, one per algorithm id; 275 parameters (Appendix A counts)", () => {
    expect(ALGS.length).toBe(26);
    expect(CLASSES.length).toBe(26);
    expect(new Set(CLASSES.map(([, C]) => new C().algorithm_id))).toEqual(new Set(ALGS.map((a) => a.id)));
    expect(ALGS.reduce((n, a) => n + a.params.length, 0)).toBe(275);
  });

  it("list, fitting (What do you want to predict?), pausable (No-Code's rule)", () => {
    expect(Model.list().length).toBe(24);
    expect(Model.list({ include_baselines: true }).length).toBe(26);
    const number = Model.fitting("number", data).map((a) => a.algorithm_id);
    expect(number).toContain("ridge");
    expect(number).not.toContain("logistic_regression");
    expect(Model.fitting("yesno", data).map((a) => a.algorithm_id)).toContain("logistic_regression");
    expect(Model.fitting("none", data).map((a) => a.algorithm_id)).toContain("kmeans");
    expect(() => Model.fitting("maybe" as never, data)).toThrow(OptionError);
    expect(new M.MLP().pausable).toBe(isPausable(getAlgorithm("mlp"), {}));
    expect(new M.MLP({ optimizer: "lbfgs" }).pausable).toBe(false);
    expect(new M.MLP({ epochs: 1 }).pausable).toBe(false);
    expect(new M.Ridge().pausable).toBe(false);
  });

  it("saveConfig writes Create Model › Download; fromConfig reads it and No-Code's own file", async () => {
    const m = new M.Ridge({ alpha_selection: "loo", alphas: [0.5, 2] });
    const f = await m.saveConfig(path.join(dir, "ridge"));
    expect(f.endsWith("ridge.json")).toBe(true);
    const cfg = JSON.parse(fs.readFileSync(f, "utf8"));
    const { createdAt: _c, ...mine } = cfg;
    const { createdAt: _d, ...ref } = modelConfigFileCore({ algorithm: getAlgorithm("ridge"), params: givenParamsOf(m), task: "auto", dataset: null, datasetName: null, targetId: null, featureIds: [], protocol: { kind: "holdout" }, validation: { mode: "split" }, answer: null, seed: "0", checkpointEveryEpochs: 0, search: { strategy: "grid", iterations: 10, metric: "auto", spaces: {} } })!;
    expect(mine).toEqual(ref);
    expect(readArtifact(fs.readFileSync(f, "utf8"), ["model"]).type).toBe("model");
    const back = await Model.fromConfig(f);
    expect(back.params).toEqual(m.params);
    // A file with every setting in force (as Create Model saves after remembered values): inactive ones dropped.
    const full = { ...cfg, params: JSON.parse(JSON.stringify(engineParamsOf(m))) };
    expect((await Model.fromConfig(full)).params).toEqual(m.params);
    await expect(Model.fromConfig(path.join(fixtures, "script.json"))).rejects.toBeInstanceOf(UnsupportedFormatError);
    await expect(Model.fromConfig({ ...cfg, algorithmId: "nope" })).rejects.toThrow(/does not exist/);
  });
});

describe("parameter parity (B, Appendix A)", () => {
  it("defaults: omitted parameters are not sent; the engine fills them (resolveAlgorithmParams) to the ParamSpec defaults", async () => {
    for (const a of ALGS) {
      const { target, features } = setup(a.id);
      const job = await captured(() => new Model(a.id).train(target, data, { features }));
      expect(job.kind, a.id).toBe("experiment.run");
      expect(job.payload.config.params, a.id).toEqual({});
      const r = await new Model(a.id).train(target, data, a.needsTarget ? { features } : { features, protocol: { kind: "none" } });
      const res = TrainingResult.resultOf(r);
      const plain = (v: unknown) => JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x)));
      expect(plain(res.params), a.id).toEqual(plain(resolveAlgorithmParams(a, {})));
      for (const s of a.params) expect(plain(res.params[s.name]), `${a.id}.${s.name}`).toEqual(plain(s.default));
    }
  }, 300_000);

  it("each parameter: a valid non-default value reaches the engine unchanged; an invalid one is OptionError naming the SDK parameter", async () => {
    const skipped: string[] = [];
    let checked = 0;
    for (const a of ALGS) {
      const { target, features } = setup(a.id);
      const names = algorithmNames(a.id);
      for (const s of a.params) {
        const v = otherValue(s, a.params);
        const deps = activating(s, a.params);
        if (v === null) {
          skipped.push(`${a.id}.${s.name}`);
          continue;
        }
        const given = { ...deps, [s.name]: v };
        const m = new Model(a.id, sdk(a.id, given));
        const job = await captured(() => m.train(target, data, { features }));
        expect(job.payload.config.params, `${a.id}.${s.name}`).toEqual(given);
        checked++;
        // Invalid: the wrong type (and outside the range where there is one).
        const bad: unknown[] = [s.type === "bool" ? "yes" : s.type === "enum" ? "zzz-not-a-choice" : s.type === "list" ? "x" : s.type === "string" ? 12 : "abc"];
        if (s.type === "int" || s.type === "number") {
          if (s.min !== undefined) bad.push(s.min - 1);
          if (s.max !== undefined) bad.push(s.max + 1);
        }
        for (const b of bad) {
          let err: unknown = null;
          try {
            new Model(a.id, sdk(a.id, { ...deps, [s.name]: b }));
          } catch (e) {
            err = e;
          }
          if (s.type === "string" && err === null) continue;
          expect(err, `${a.id}.${s.name} = ${JSON.stringify(b)}`).toBeInstanceOf(OptionError);
          expect((err as Error).message, `${a.id}.${s.name}`).toContain(`"${names.toSdk[s.name] ?? s.name}"`);
        }
      }
    }
    console.log(`parameters: ${checked} checked with a non-default value; no other valid value for: ${skipped.join(", ") || "none"}`);
    expect(checked + skipped.length).toBe(275);
    expect(skipped.length).toBeLessThanOrEqual(5);
  }, 300_000);

  it("only the given parameters are sent (no SDK-side defaults); dependsOn refused when its condition is false", async () => {
    const job = await captured(() => new M.Ridge({ alpha: 0.5 }).train("yreg", data, { features: { include: ["x1"] } }));
    expect(job.payload.config.params).toEqual({ alpha: 0.5 });
    expect(() => new M.Ridge({ alphas: [1, 2] })).toThrow(/"alphas" applies only when "alpha_selection" is "loo"/);
  });

  it("report-only parameters are accepted and documented as such", () => {
    const ro = ALGS.flatMap((a) => a.params.filter((p) => p.reportOnly).map((p) => [a.id, p] as const));
    expect(ro.length).toBe(3);
    for (const [id, p] of ro) expect(() => new Model(id, sdk(id, { ...activating(p, getAlgorithm(id).params), [p.name]: otherValue(p, getAlgorithm(id).params) }))).not.toThrow();
    const gen = fs.readFileSync(path.join(repoRoot, "sdk/node/src/models/classes.generated.ts"), "utf8");
    expect(gen.match(/Report only/g)!.length).toBe(3);
    void isActive;
  });
});

describe("model files and the training's files (E)", () => {
  it("save: No-Code's model JSON, atomically; the identity is set after the save; load gives the same model, the file unchanged", async () => {
    const r = await new M.LogisticRegression().train("ycls", data, { features: { include: ["x1", "x2"] } });
    expect(r.model.model_identity).toEqual({ file_name: null, model_type: "logistic_regression", model_fingerprint: null });
    const f = await r.model.save(path.join(dir, "lr"));
    const bytes = fs.readFileSync(f);
    expect(r.model.model_identity).toEqual({ file_name: "lr.json", model_type: "logistic_regression", model_fingerprint: `sha256:${sha256Hex(bytes)}` });
    expect(readArtifact(bytes.toString("utf8"), ["training"]).items[0]!.format).toBe("spinoml-model");
    const m = await Model.load(f);
    expect(fs.readFileSync(f)).toEqual(bytes);
    expect(m.model_identity.model_fingerprint).toBe(`sha256:${sha256Hex(bytes)}`);
    expect(m.toJSON()).toEqual(r.model.toJSON());
    expect([m.algorithm_id, m.target, m.feature_names, m.labels, m.task]).toEqual(["logistic_regression", "ycls", ["x1", "x2"], ["false", "true"], "binary"]);
    expect(fs.readdirSync(dir).filter((x) => x.includes(".tmp"))).toEqual([]);
  });

  it("load: the browser's model files (v2); errors for what is not a model or a newer format", async () => {
    for (const alg of ["logistic_regression", "random_forest_classifier", "mlp"]) {
      const f = path.join(fixtures, `${alg}_model.json`);
      const before = sha256Hex(fs.readFileSync(f));
      const m = await Model.load(f);
      expect(m.algorithm_id).toBe(alg);
      expect(m.embedded_preprocessing).toBe(true);
      expect(sha256Hex(fs.readFileSync(f))).toBe(before);
    }
    await expect(Model.load(writeFile(dir, "bad.json", "{"))).rejects.toBeInstanceOf(ModelFormatError);
    await expect(Model.load(path.join(fixtures, "script.json"))).rejects.toBeInstanceOf(ModelFormatError);
    const future = { ...JSON.parse(fs.readFileSync(path.join(fixtures, "mlp_model.json"), "utf8")), modelFormatVersion: "9.0.0" };
    await expect(Model.load(writeFile(dir, "future.json", JSON.stringify(future)))).rejects.toBeInstanceOf(UnsupportedFormatError);
  });

  it("outputs, metrics (JSON / CSV), report (HTML / Markdown), predictions and training configuration: Train › Download's files", async () => {
    const r = await new M.LogisticRegression().train("ycls", data, { features: { include: ["x1", "x2"] } });
    const kinds: Array<[Promise<string>, string[]]> = [
      [r.saveOutputs(path.join(dir, "o")), ["training"]],
      [r.saveMetrics(path.join(dir, "m")), ["training"]],
      [r.saveTrainingConfig(path.join(dir, "t")), ["trainingConfig"]],
    ];
    for (const [p, types] of kinds) expect(readArtifact(fs.readFileSync(await p, "utf8"), types as never).items.length).toBe(1);
    const csvF = await r.saveMetrics(path.join(dir, "m.csv"));
    expect(fs.readFileSync(csvF, "utf8").split("\n")[0]).toBe("set,metric,mean,std,min,max,n,baseline_mean");
    expect(fs.readFileSync(await r.saveReport(path.join(dir, "rep")), "utf8")).toMatch(/^<!DOCTYPE html>/i);
    expect(fs.readFileSync(await r.saveReport(path.join(dir, "rep.md")), "utf8")).toMatch(/^# /);
    expect(fs.readFileSync(await r.savePredictionsCsv(path.join(dir, "pred")), "utf8").split("\n")[0]).toBe("row_id,set,true_ycls,predicted_ycls,proba_false,proba_true");
    await expect(r.saveMetrics(path.join(dir, "x"), { format: "xml" as never })).rejects.toBeInstanceOf(OptionError);
    const pca = await new M.PCA().train(null, data, { features: { include: ["x1", "x2", "x3"] } });
    await expect(pca.savePredictionsCsv(path.join(dir, "p2"))).rejects.toBeInstanceOf(UnsupportedOperationError);
  });

  it("exportForeign: the linear payload of Train › Download for the offered formats; others refused", async () => {
    const r = await new M.Ridge().train("yreg", data, { features: { include: ["x1", "x2"] } });
    const f = await r.model.exportForeign("onnx", path.join(dir, "ridge_payload"));
    expect(fs.readFileSync(f, "utf8")).toBe(foreignPayloadToJson(buildLinearForeignPayload(TrainedModel.fileOf(r.model))));
    await expect(r.model.exportForeign("keras", path.join(dir, "x"))).rejects.toBeInstanceOf(UnsupportedOperationError);
    const lr = await new M.LogisticRegression().train("ycls", data, { features: { include: ["x1"] } });
    await expect(lr.model.exportForeign("onnx", path.join(dir, "y"))).rejects.toThrow(/not proven/);
  });
});

describe("hyperparameter search (F)", () => {
  it("the same trials and scores as a direct runSearch; useBest gives the model with the best settings", async () => {
    const s = await new M.Ridge().search("yreg", data, { spaces: { alpha: [0.01, 1, 100] }, features: { include: ["x1", "x2", "x3"] }, protocol: { kind: "kfold", n_folds: 3 } });
    const st = stateOf(data);
    const tid = st.ds.columns.find((c) => c.meta.name === "yreg")!.meta.id;
    const roles = experimentRolesCore(st.ds, st.roles, tid, { mode: "include", explicit: ["x1", "x2", "x3"].map((n) => st.ds.columns.find((c) => c.meta.name === n)!.meta.id), rules: [] });
    const b = await buildExperimentCore({ dataset: st.ds, roles, algorithmId: "ridge", params: {}, task: taskInForce(st.ds.columns.find((c) => c.meta.id === tid)!, null), protocol: { kind: "kfold", test: 0.2, stratify: true, shuffle: true, nFolds: 3, nRepeats: 3 }, seed: "0", validation: null });
    const config: SearchConfig = { ...b.config, search: { strategy: "grid", space: { alpha: { kind: "list", values: [0.01, 1, 100] } }, nIter: 10, seed: "0", refitBest: true } };
    const ref = await runSearch(ex, b.input, config);
    expect(s.trials.map((t) => [t.params, t.score, t.std, t.error])).toEqual(ref.trials.map((t) => [t.params, t.score, t.std, t.error]));
    expect([s.best_index, s.metric, s.higher_is_better, s.best_params]).toEqual([ref.bestIndex, ref.metric, ref.higherIsBetter, ref.bestParams]);
    expect(s.best_score).toBe(ref.trials[ref.bestIndex!]!.score);
    expect(s.best!.summary).toEqual(JSON.parse(JSON.stringify(ref.best!.summary)));
    expect(s.useBest().params.alpha).toBe(ref.bestParams!.alpha);
    // Random search, metric and ranges.
    const rnd = await new M.Ridge().search("yreg", data, { strategy: "random", iterations: 4, metric: "mae", spaces: { alpha: { kind: "log_uniform", low: 0.01, high: 10 } }, features: { include: ["x1", "x2"] } });
    expect(rnd.trials.length).toBe(4);
    expect(rnd.metric).toBe("mae");
    await expect(new M.Ridge().search("yreg", data, { spaces: { alfa: [1] } })).rejects.toThrow(/did you mean "alpha"/);
    await expect(new M.Ridge().search("yreg", data, { spaces: {} })).rejects.toThrow(/search space is empty/);
    await expect(new M.Ridge().search("yreg", data, { spaces: { alpha: { kind: "uniform", low: 2, high: 1 } } })).rejects.toThrow(/low < high/);
  });
});
