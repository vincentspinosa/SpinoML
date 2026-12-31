/**
 * `Model`: an algorithm and its parameters, checked against the algorithm's ParamSpec when it is made (types,
 * ranges, choices, null, `dependsOn`; unknown names are refused). The classes of classes.generated.ts are
 * this with the algorithm id fixed.
 * - `train` / `search` / `preflight` (train.ts, search.ts).
 * - `saveConfig` / `Model.fromConfig`: its configuration file (`spinoml-model-config`).
 * - `Model.load`: a model file (`spinoml-model`).
 */
import { checkSignal } from "../internal/abort";
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import "../../../src/models/specs";
import "../../../src/metrics/specs";
import { getAlgorithm, hasAlgorithm, listAlgorithms, resolveAlgorithmParams } from "../../../src/models/registry";
import { defaultsOf, isActive, type ParamValues } from "../../../src/core/params";
import { algorithmFits, ANSWERS, answerTask, fittingTargets, isPausable, type PredictAnswer } from "../../../src/workflow/training";
import { modelConfigFileCore } from "../../../src/workflow/training-files";
import { readArtifact, type ModelConfigFile } from "../../../src/registry/formats";
import type { SearchOutcome } from "../../../src/search/experiment-search";
import { Dataset, requireImported } from "../data/dataset";
import { CancelledError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { closest, validateOptions } from "../internal/options";
import { writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { Run } from "./run";
import { refuseBlockers, TrainingRun, wrap, type CheckpointOptions } from "./training-run";
import { SEARCH_KEYS, searchConfigOf, searchView, type SearchOptions, type SearchResultView } from "./search";
import { preflightOf, prepareTraining, type PreflightReport, type PreparedTraining, type TrainingProgress, type TrainOptions } from "./train";
import { loadModelFile, modelFromJSON, modelFileOf, TrainedModel, TrainingResult } from "./trained";

/** `train` options of the lifecycle: checkpoint files and resuming (the MLP trained in epochs). */
export interface TrainLifecycleOptions {
  checkpoint?: CheckpointOptions;
  /** A checkpoint file (or its object) to continue from: the same training (refused otherwise). */
  resumeFrom?: string | Record<string, unknown>;
}

export { TrainingRun };

export interface AlgorithmInfo {
  algorithmId: string;
  label: string;
  family: string;
  needsTarget: boolean;
  baseline: boolean;
}

const engineParams = new WeakMap<Model, ParamValues>();
const givenParams = new WeakMap<Model, ParamValues>();

/**
 * The parameters the user gave: what is sent to the engine, which fills the
 * others with `resolveAlgorithmParams`, so the package adds no default of its own.
 */
export function givenParamsOf(m: Model): ParamValues {
  return structuredClone(givenParams.get(m)!);
}

function infoOf(a: ReturnType<typeof getAlgorithm>): AlgorithmInfo {
  return { algorithmId: a.id, label: a.label, family: a.family, needsTarget: a.needsTarget, baseline: !!a.baseline };
}

/** Stored values (a configuration file, a search's best candidate) → a Model: only the parameters in force (`dependsOn`). */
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
  return new Model(algorithmId, active);
}

/** A search in progress: await it for the SearchResult. */
export class SearchRun extends Run<SearchResult> {
  /** @internal */
  override follow(signal: AbortSignal | undefined): void {
    super.follow(signal);
  }
}

/** What a search found, with the best candidate refitted (`best`) and the Model to use. */
export interface SearchResult extends SearchResultView {
  /** The best candidate refitted with the full protocol (null when every candidate failed). */
  best: TrainingResult | null;
  /** The model with the best settings (this model's other settings kept). */
  useBest(): Model;
}

/** The settings of the calibrated classifier's base model: an object (or its JSON text), checked like those of that model. */
function withBaseParams(params: Record<string, unknown>): Record<string, unknown> {
  let base = params?.baseParams;
  if (base === undefined) return params;
  if (typeof base === "string") {
    try {
      base = JSON.parse(base || "{}");
    } catch {
      throw new OptionError('Calibrated classifier parameters: "baseParams" is an object, for example { C: 0.5 }, or its JSON text.', { option: "baseParams" });
    }
  }
  if (!base || typeof base !== "object" || Array.isArray(base)) throw new OptionError('Calibrated classifier parameters: "baseParams" is an object, for example { C: 0.5 }.', { option: "baseParams" });
  const checked = new Model((params.baseAlgorithm as string | undefined) ?? "logistic_regression", base as Record<string, unknown>);
  return { ...params, baseParams: JSON.stringify(givenParamsOf(checked), (_k, v: unknown) => (typeof v === "bigint" ? v.toString() : v)) };
}

export class Model {
  readonly algorithmId: string;
  readonly label: string;
  /** Effective parameters (the defaults filled in). */
  readonly params: Readonly<Record<string, unknown>>;

  constructor(algorithmId: string, params: Record<string, unknown> = {}) {
    if (typeof algorithmId !== "string" || !hasAlgorithm(algorithmId)) {
      const ids = listAlgorithms({ includeBaselines: true }).map((a) => a.id);
      const c = typeof algorithmId === "string" ? closest(algorithmId, ids) : [];
      throw new OptionError(`Unknown algorithm ${JSON.stringify(algorithmId)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. Model.list() gives every algorithm.`, { algorithmId, suggestions: c });
    }
    const spec = getAlgorithm(algorithmId);
    const given = validateOptions(spec.params, algorithmId === "calibrated" ? withBaseParams(params) : params, `${spec.label} parameters`);
    const effective = resolveAlgorithmParams(spec, given);
    engineParams.set(this, effective);
    givenParams.set(this, given);
    this.algorithmId = algorithmId;
    this.label = spec.label;
    this.params = Object.freeze({ ...effective });
  }

  /** The MLP trained in epochs can pause (not with L-BFGS, more than one epoch). */
  get pausable(): boolean {
    return isPausable(getAlgorithm(this.algorithmId), givenParams.get(this)!);
  }

  /** Every algorithm (the 12; with the 2 baselines when asked). */
  static list(options: { includeBaselines?: boolean } = {}): AlgorithmInfo[] {
    const v = validateOptions([{ name: "includeBaselines", type: "bool", default: false }], options, "Model.list");
    return listAlgorithms({ includeBaselines: v.includeBaselines === true }).map(infoOf);
  }

  /** The algorithms for an answer, when the dataset has a column that fits it. */
  static fitting(answer: PredictAnswer, data: Dataset): AlgorithmInfo[] {
    if (!ANSWERS.includes(answer)) throw new OptionError(`Model.fitting: the answer is ${ANSWERS.map((a) => `"${a}"`).join(", ")}.`, { option: "answer" });
    if (!(data instanceof Dataset)) throw new OptionError("Model.fitting: give a Dataset.", {});
    const s = requireImported(data, "Model.fitting");
    if (answer !== "none" && fittingTargets(s.ds, answer).length === 0) return [];
    return listAlgorithms().filter((a) => algorithmFits(a, answerTask(answer))).map(infoOf);
  }

  /** Write the model's configuration file (its algorithm and settings, no training). `.json` is added without an extension. */
  async saveConfig(file: string): Promise<string> {
    const p = path.extname(path.resolve(file)) ? path.resolve(file) : `${path.resolve(file)}.json`;
    await writeAtomic(p, JSON.stringify(this.toConfig(), null, 2));
    return p;
  }

  /** The configuration file's object: what `saveConfig` writes and `Model.fromConfig` reads. */
  toConfig(): Record<string, unknown> {
    return modelConfigFileCore(getAlgorithm(this.algorithmId), givenParams.get(this)!) as unknown as Record<string, unknown>;
  }

  /** A model configuration file: its algorithm and the settings in force. */
  static async fromConfig(file: string | Record<string, unknown>): Promise<Model> {
    const text = typeof file === "string" ? (await readSpinomlFile(file, ["spinoml-model-config"], "Model.fromConfig")).text : JSON.stringify(file);
    let cfg: ModelConfigFile;
    try {
      cfg = readArtifact(text, ["model"]).items[0]!.value as ModelConfigFile;
    } catch (err) {
      throw new UnsupportedFormatError(`Model.fromConfig: ${(err as Error).message}`, {});
    }
    if (!hasAlgorithm(cfg.algorithmId)) throw new UnsupportedFormatError(`Model.fromConfig: Algorithm "${cfg.algorithmId}" does not exist.`, { algorithmId: cfg.algorithmId });
    return modelFromEngine(cfg.algorithmId, cfg.params ?? {});
  }

  /** A model file (`spinoml-model`). The file is never changed. */
  static load(file: string): Promise<TrainedModel> {
    return loadModelFile(file);
  }

  /** A trained model from memory (a database, object storage): its object (`toJSON`), the JSON text, or the file's bytes. */
  static fromJSON(value: unknown): Promise<TrainedModel> {
    return modelFromJSON(value);
  }

  /**
   * Train the model: `target` is a column name or 0-based index (`null`: no target, for the
   * unsupervised algorithms, which only compare a target given with what they found; omitted: the training configuration's target, else the dataset's).
   */
  train(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & TrainLifecycleOptions = {}): TrainingRun {
    const spec = getAlgorithm(this.algorithmId);
    return TrainingRun.start(spec, givenParamsOf(this), target, data, options as Record<string, unknown>, `${spec.label}.train`);
  }

  /** Hyperparameter search: the searched settings on this model's others, the best one refitted. */
  search(target: string | number | null | undefined, data: string | Dataset, options: SearchOptions & TrainOptions): SearchRun {
    const spec = getAlgorithm(this.algorithmId);
    const params = givenParamsOf(this);
    const where = `${spec.label}.search`;
    const run = new SearchRun(["progress"], async ({ emit, setCancel, running }) => {
      if (!options || typeof options !== "object") throw new OptionError(`${where}: give the options with "spaces".`, {});
      checkSignal(options.signal, where);
      const searchOpts: Record<string, unknown> = {};
      const trainOpts: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(options)) if (k !== "signal") ((SEARCH_KEYS as readonly string[]).includes(k) ? searchOpts : trainOpts)[k] = v;
      const p = await prepareTraining(spec, params, target, data, trainOpts, where);
      refuseBlockers(p, where);
      const config = searchConfigOf(spec, p, searchOpts, where);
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
      const view = searchView(o, p.evalLabel);
      let best: TrainingResult | null = null;
      if (o.best) {
        const bestPrepared: PreparedTraining = { ...p, config: { ...p.config, params: { ...(p.config.params ?? {}), ...(o.preset?.params ?? {}) } as never } };
        best = new TrainingResult(o.best, bestPrepared, new TrainedModel(await modelFileOf(o.best, bestPrepared, p.prep)), null);
      }
      const algorithmId = this.algorithmId;
      return {
        ...view,
        best,
        useBest(): Model {
          if (!o.preset) throw new OptionError(`${where}: no candidate succeeded, so there is no best model. The first one stopped with: ${o.trials[0]?.error}`, {});
          // This model's settings, with the best candidate's searched ones.
          const merged = { ...params, ...(o.bestParams ?? {}) };
          return modelFromEngine(algorithmId, merged);
        },
      };
    });
    if (options?.signal instanceof AbortSignal) run.follow(options.signal);
    return run;
  }

  /** What would stop the training of this model on this data, and the problems of the dataset. Nothing runs. */
  async preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions = {}): Promise<PreflightReport> {
    const spec = getAlgorithm(this.algorithmId);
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
