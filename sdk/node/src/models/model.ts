/**
 * `Model` (SDK Implementation §18.7): an algorithm and its parameters, checked against the
 * algorithm's ParamSpec when it is made (types, ranges, choices, null, `dependsOn`; unknown names
 * are refused). The 26 classes (classes.generated.ts) are this with the algorithm id fixed.
 * - `train` / `search` / `preflight`: Train a Model (train.ts, search.ts).
 * - `saveConfig` / `Model.fromConfig`: Create Model › Download / Upload (`spinoml-model-config`).
 * - `Model.load`: a model file (`spinoml-model`), as Predict reads it.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import "../../../../src/models/specs";
import "../../../../src/metrics/specs";
import { getAlgorithm, hasAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../../../src/models/registry";
import { defaultsOf, isActive, type ParamValues } from "../../../../src/core/params";
import { algorithmFits, ANSWERS, answerTask, fittingTargets, isPausable, type PredictAnswer } from "../../../../src/app-core/training";
import { modelConfigFileCore } from "../../../../src/app-core/training-files";
import { readArtifact, type ModelConfigFile } from "../../../../src/registry/formats";
import type { ExperimentResult } from "../../../../src/evaluation/protocol";
import type { SearchOutcome } from "../../../../src/search/experiment-search";
import { Dataset, requireImported } from "../data/dataset";
import { CancelledError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { algorithmNames, toSdkKeys } from "../internal/names";
import { closest, validateOptions } from "../internal/options";
import { readBytes, writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { Run } from "./run";
import { refuseBlockers, TrainingRun, wrap, type CheckpointOptions } from "./training-run";
import { SEARCH_KEYS, searchConfigOf, searchView, type SearchOptions, type SearchResultView } from "./search";
import { preflightOf, prepareTraining, type PreflightReport, type PreparedTraining, type TrainingProgress, type TrainOptions } from "./train";
import { loadModelFile, modelFileOf, TrainedModel, TrainingResult } from "./trained";

/** `train` options of the lifecycle (§13): checkpoint files and resuming (the MLP trained in epochs). */
export interface TrainLifecycleOptions {
  checkpoint?: CheckpointOptions;
  /** A checkpoint file (or its object) to continue from: the same training (refused otherwise). */
  resume_from?: string | Record<string, unknown>;
}

export { TrainingRun };

export interface AlgorithmInfo {
  algorithm_id: string;
  label: string;
  family: string;
  needs_target: boolean;
  baseline: boolean;
  predicts_new_data: boolean;
}

const engineParams = new WeakMap<Model, ParamValues>();
const givenParams = new WeakMap<Model, ParamValues>();

/** The model's parameters with engine names, defaults filled in (what `params` shows). */
export function engineParamsOf(m: Model): ParamValues {
  return structuredClone(engineParams.get(m)!);
}

/**
 * The parameters the user gave (engine names): what Train a Model sends to the engine
 * (`paramsInForce` without remembered values: the page's changes only); the engine fills the
 * others with `resolveAlgorithmParams`, so there are no SDK-side defaults.
 */
export function givenParamsOf(m: Model): ParamValues {
  return structuredClone(givenParams.get(m)!);
}

function infoOf(a: ReturnType<typeof getAlgorithm>): AlgorithmInfo {
  return { algorithm_id: a.id, label: a.label, family: a.family, needs_target: a.needsTarget, baseline: !!a.baseline, predicts_new_data: a.supports.predictsNewData };
}

/** Engine-named values (a configuration file, a search's best candidate) → a Model: only the parameters in force (`dependsOn`), as Create Model shows them. */
function modelFromEngine(algorithmId: string, values: Record<string, unknown>): Model {
  const spec = getAlgorithm(algorithmId);
  const given: ParamValues = {};
  for (const [k, v] of Object.entries(values)) {
    const s = spec.params.find((p) => p.name === k);
    if (!s) continue;
    given[k] = s.type === "seed" && typeof v === "string" && /^\d+$/.test(v) ? BigInt(v) : (v as ParamValues[string]);
  }
  const effective = { ...defaultsOf(spec.params), ...given };
  const active: ParamValues = {};
  for (const s of spec.params) if (s.name in given && isActive(s, effective)) active[s.name] = given[s.name]!;
  return new Model(algorithmId, toSdkKeys(active, algorithmNames(algorithmId)));
}

/** A search in progress: await it for the SearchResult. */
export class SearchRun extends Run<SearchResult> {}

/** What a search found, with the best candidate refitted (`best`) and the Model to use. */
export interface SearchResult extends SearchResultView {
  /** The best candidate refitted with the full protocol (null when every candidate failed). */
  best: TrainingResult | null;
  /** The model with the best settings (this model's other settings kept). */
  useBest(): Model;
}

export class Model {
  readonly algorithm_id: string;
  readonly label: string;
  /** Effective parameters (the No-Code defaults filled in), SDK names. */
  readonly params: Readonly<Record<string, unknown>>;

  constructor(algorithm_id: string, params: Record<string, unknown> = {}) {
    if (typeof algorithm_id !== "string" || !hasAlgorithm(algorithm_id)) {
      const ids = listAlgorithms({ includeBaselines: true }).map((a) => a.id);
      const c = typeof algorithm_id === "string" ? closest(algorithm_id, ids) : [];
      throw new OptionError(`Unknown algorithm ${JSON.stringify(algorithm_id)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. Model.list() gives every algorithm.`, { algorithm_id, suggestions: c });
    }
    const spec = getAlgorithm(algorithm_id);
    const names = algorithmNames(algorithm_id);
    const given = validateOptions(spec.params, params, `${spec.label} parameters`, names);
    const effective = resolveAlgorithmParams(spec, given);
    engineParams.set(this, effective);
    givenParams.set(this, given);
    this.algorithm_id = algorithm_id;
    this.label = spec.label;
    this.params = Object.freeze(toSdkKeys(effective, names));
  }

  /** The MLP trained in epochs can pause (No-Code's rule: not L-BFGS, more than one epoch). */
  get pausable(): boolean {
    return isPausable(getAlgorithm(this.algorithm_id), givenParams.get(this)!);
  }

  /** Every algorithm (the 24; with the 2 baselines when asked). */
  static list(options: { include_baselines?: boolean } = {}): AlgorithmInfo[] {
    const v = validateOptions([{ name: "includeBaselines", type: "bool", default: false }], options, "Model.list");
    return listAlgorithms({ includeBaselines: v.includeBaselines === true }).map(infoOf);
  }

  /** Train › "What do you want to predict?": the algorithms for an answer, when the dataset has a column that fits it. */
  static fitting(answer: PredictAnswer, data: Dataset): AlgorithmInfo[] {
    if (!ANSWERS.includes(answer)) throw new OptionError(`Model.fitting: the answer is ${ANSWERS.map((a) => `"${a}"`).join(", ")}.`, { option: "answer" });
    if (!(data instanceof Dataset)) throw new OptionError("Model.fitting: give a Dataset.", {});
    const s = requireImported(data, "Model.fitting");
    if (answer !== "none" && fittingTargets(s.ds, answer).length === 0) return [];
    return listAlgorithms().filter((a) => algorithmFits(a, answerTask(answer))).map(infoOf);
  }

  /** Create Model › Download (`spinoml-model-config`, no dataset): Create Model and Train upload it. `.json` is added without an extension. */
  async saveConfig(file: string): Promise<string> {
    const cfg = modelConfigFileCore({
      algorithm: getAlgorithm(this.algorithm_id),
      params: givenParams.get(this)!,
      task: "auto",
      dataset: null,
      datasetName: null,
      targetId: null,
      featureIds: [],
      protocol: { kind: "holdout" },
      validation: { mode: "split" },
      answer: null,
      seed: "0",
      checkpointEveryEpochs: 0,
      search: { strategy: "grid", iterations: 10, metric: "auto", spaces: {} },
    })!;
    const p = path.extname(path.resolve(file)) ? path.resolve(file) : `${path.resolve(file)}.json`;
    await writeAtomic(p, JSON.stringify(cfg, null, 2));
    return p;
  }

  /** A model configuration file (Create Model › Download): its algorithm and the settings in force. */
  static async fromConfig(file: string | Record<string, unknown>): Promise<Model> {
    const text = typeof file === "string" ? (await readSpinomlFile(file, ["spinoml-model-config"], "Model.fromConfig")).text : JSON.stringify(file);
    let cfg: ModelConfigFile;
    try {
      cfg = readArtifact(text, ["model"]).items[0]!.value as ModelConfigFile;
    } catch (err) {
      throw new UnsupportedFormatError(`Model.fromConfig: ${(err as Error).message}`, {});
    }
    if (!hasAlgorithm(cfg.algorithmId)) throw new UnsupportedFormatError(`Model.fromConfig: Algorithm "${cfg.algorithmId}" does not exist in this version.`, { algorithm_id: cfg.algorithmId });
    return modelFromEngine(cfg.algorithmId, cfg.params ?? {});
  }

  /** A model file (`spinoml-model` v1 or v2), as No-Code's Predict reads it. The file is never changed. */
  static load(file: string): Promise<TrainedModel> {
    return loadModelFile(file);
  }

  /**
   * Train a Model: `target` is a column name or 0-based index (`null`: no target, for the
   * unsupervised algorithms; omitted: the training configuration's target, else the dataset's).
   */
  train(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & TrainLifecycleOptions = {}): TrainingRun {
    const spec = getAlgorithm(this.algorithm_id);
    return TrainingRun.start(spec, givenParamsOf(this), target, data, options as Record<string, unknown>, `${spec.label}.train`);
  }

  /** Train › Hyperparameter search: the searched settings on this model's others, the best one refitted. */
  search(target: string | number | null | undefined, data: string | Dataset, options: SearchOptions & TrainOptions): SearchRun {
    const spec = getAlgorithm(this.algorithm_id);
    const params = givenParamsOf(this);
    const names = algorithmNames(this.algorithm_id);
    const where = `${spec.label}.search`;
    return new SearchRun(["progress"], async ({ emit, setCancel, running }) => {
      if (!options || typeof options !== "object") throw new OptionError(`${where}: give the options with "spaces".`, {});
      const searchOpts: Record<string, unknown> = {};
      const trainOpts: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(options)) ((SEARCH_KEYS as readonly string[]).includes(k) ? searchOpts : trainOpts)[k] = v;
      const p = await prepareTraining(spec, params, target, data, trainOpts, where);
      refuseBlockers(p, where);
      const config = searchConfigOf(spec, names, p, searchOpts, where);
      const job = workerPool().submit<SearchOutcome>("experiment.search", { input: p.input, config }, {
        onProgress: (pr) => {
          running();
          if (pr.stage === "model") return;
          const view: TrainingProgress = { stage: String(pr.stage ?? ""), done: Number(pr.done ?? 0), total: Number(pr.total ?? 0) };
          emit("progress", view);
          p.onProgress?.(view);
        },
      });
      setCancel((force) => job.cancel({ force }));
      running();
      let o: SearchOutcome;
      try {
        o = await job.promise;
      } catch (err) {
        throw wrap(err);
      }
      const view = searchView(o, names, p.evalLabel);
      let best: TrainingResult | null = null;
      if (o.best) {
        const bestPrepared: PreparedTraining = { ...p, config: { ...p.config, params: { ...(p.config.params ?? {}), ...(o.preset?.params ?? {}) } as never } };
        best = new TrainingResult(o.best, bestPrepared, new TrainedModel(await modelFileOf(o.best, bestPrepared, p.prep)), null);
      }
      const algorithmId = this.algorithm_id;
      return {
        ...view,
        best,
        useBest(): Model {
          if (!o.preset) throw new OptionError(`${where}: no candidate succeeded, so there is no best model.`, {});
          // This model's settings, with the best candidate's searched ones.
          const merged = { ...params, ...(o.bestParams ?? {}) };
          return modelFromEngine(algorithmId, merged);
        },
      };
    });
  }

  /** Train's pre-flight for this model on this data: what stops the training, and the dataset problems. Nothing runs. */
  async preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions = {}): Promise<PreflightReport> {
    const spec = getAlgorithm(this.algorithm_id);
    return preflightOf(await prepareTraining(spec, givenParamsOf(this), target, data, options, `${spec.label}.preflight`));
  }

  /** `Model.preflight(target, data, { model, ...options })`: the same, for a Model or an algorithm id. */
  static async preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & { model: Model | string }): Promise<PreflightReport> {
    const { model, ...rest } = options ?? ({} as never);
    const m = model instanceof Model ? model : typeof model === "string" ? new Model(model) : null;
    if (!m) throw new OptionError('Model.preflight: give the model in "model" (a Model or an algorithm id).', { option: "model" });
    return m.preflight(target, data, rest);
  }
}

export { CancelledError };
