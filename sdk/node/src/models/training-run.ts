/**
 * The training lifecycle (SDK Implementation §13, Step 9): progress, epochs and log events;
 * checkpoints, pause and resume (the MLP trained in epochs); cancel (every model).
 * It does what Train a Model's `fit` does with the website's "experiment.run" job:
 * - a pausable training reports a checkpoint at each chunk boundary (`checkpoints: true`; the 20
 *   progress chunks of `chunkEnds`, plus every multiple of `every_epochs`), stamped with the
 *   training's key (`trainingKey`), label and time;
 * - a checkpoint file is written at every multiple of `every_epochs` (`checkpointFileName`,
 *   `serializeCheckpoint`; written atomically);
 * - pause: the first checkpoint after the request is kept and the job is stopped; resume runs the
 *   job again from it (`resume`), which continues the same trajectory;
 * - `resume_from`: a checkpoint file, refused when it belongs to another training (the key).
 */
import { readSpinomlFile } from "../internal/files";
import fs from "node:fs/promises";
import path from "node:path";
import { checkpointFileName, isPausable, trainingKey } from "../../../../src/app-core/training";
import type { ExperimentResult } from "../../../../src/evaluation/protocol";
import { checkpointProgress, parseCheckpoint, serializeCheckpoint, type TrainingCheckpoint } from "../../../../src/engine/mlp-checkpoint";
import type { ParamValues } from "../../../../src/core/params";
import { t } from "../../../../src/i18n/translate";
import type { AlgorithmSpec } from "../../../../src/models/registry";
import { CancelledError, CheckpointMismatchError, EngineError, FileError, OptionError, SpinoMLError, UnsupportedFormatError, UnsupportedOperationError, isCancellation } from "../internal/errors";
import { readBytes, writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import type { JobHandle } from "../runtime/pool";
import { Run } from "./run";
import { prepareTraining, type PreparedTraining, type TrainingProgress } from "./train";
import { modelFileOf, TrainedModel, TrainingResult } from "./trained";

/** Where a training stands at a checkpoint. */
export interface TrainingCheckpointInfo {
  /** The file written for it (null when no file was written). */
  path: string | null;
  /** Epochs done of the fit in progress, of `epochs`. */
  epoch: number;
  epochs: number;
  /** Index of the fit in progress (0 for a single fit; folds of a cross-validation count up). */
  fit: number;
  /** Fits of this training that had finished. */
  finished_fits: number;
  saved_at: string;
}

export interface CheckpointOptions {
  /** Write a checkpoint file every this many epochs (0: none; pause still writes one when `directory` is set). */
  every_epochs?: number;
  /** The folder of the checkpoint files (made when missing). */
  directory?: string;
  /** One file name for every checkpoint (each replaces the last); default No-Code's `<label>_fit<k>_epoch<e>_checkpoint.json`. */
  file_name?: string;
}

/** Engine errors that are not the SDK's: EngineError with the engine's message. */
export function wrap(err: unknown): unknown {
  if (err instanceof SpinoMLError) return err;
  const m = (err as Error)?.message ?? String(err);
  return new EngineError(m, { causes: [m] }, { cause: err });
}

export function refuseBlockers(p: PreparedTraining, where: string): void {
  if (!p.blockers.length) return;
  throw new OptionError(`${where}: ${p.blockers.map((b) => b.text).join(" ")}`, { blockers: p.blockers.map((b) => ({ ...b })) });
}

const PAUSE_RULE = "only the neural network (MLP) trained in epochs can pause: not with the L-BFGS optimizer, not with a single epoch";

function checkpointOptions(v: unknown, where: string): { every: number; directory: string | null; fileName: string | null } | null {
  if (v === undefined || v === null) return null;
  if (typeof v !== "object" || Array.isArray(v)) throw new OptionError(`${where}: "checkpoint" is { every_epochs, directory, file_name }.`, { option: "checkpoint" });
  const o = v as Record<string, unknown>;
  const bad = Object.keys(o).filter((k) => !["every_epochs", "directory", "file_name"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown "checkpoint" key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (keys: every_epochs, directory, file_name).`, { option: "checkpoint" });
  const every = o.every_epochs ?? 0;
  if (typeof every !== "number" || !Number.isInteger(every) || every < 0) throw new OptionError(`${where}: "checkpoint.every_epochs" is a whole number ≥ 0.`, { option: "checkpoint.every_epochs" });
  if (o.directory !== undefined && (typeof o.directory !== "string" || !o.directory)) throw new OptionError(`${where}: "checkpoint.directory" is a folder path.`, { option: "checkpoint.directory" });
  if (o.file_name !== undefined && (typeof o.file_name !== "string" || !o.file_name || /[\\/]/.test(o.file_name))) throw new OptionError(`${where}: "checkpoint.file_name" is a file name (no folder).`, { option: "checkpoint.file_name" });
  if (every > 0 && o.directory === undefined) throw new OptionError(`${where}: "checkpoint.every_epochs" writes files: give "checkpoint.directory".`, { option: "checkpoint.directory" });
  return { every, directory: (o.directory as string | undefined) ? path.resolve(o.directory as string) : null, fileName: (o.file_name as string | undefined) ?? null };
}

/** A checkpoint file (path) or its object, read as Train › Upload checkpoint reads it. */
export async function readCheckpoint(v: unknown, where: string): Promise<TrainingCheckpoint> {
  let text: string;
  if (typeof v === "string") text = (await readSpinomlFile(v, ["spinoml-training-checkpoint"], where)).text;
  else if (v && typeof v === "object" && !Array.isArray(v)) text = serializeCheckpoint(v as TrainingCheckpoint);
  else throw new OptionError(`${where}: "resume_from" is the path of a checkpoint file or its object.`, { option: "resume_from" });
  try {
    return parseCheckpoint(text);
  } catch (err) {
    throw new UnsupportedFormatError(`${where}: "resume_from": ${(err as Error).message}`, { option: "resume_from" });
  }
}

function infoOf(cp: TrainingCheckpoint, file: string | null): TrainingCheckpointInfo {
  const p = checkpointProgress(cp);
  return { path: file, epoch: p?.epoch ?? 0, epochs: p?.epochs ?? 0, fit: p?.fit ?? 0, finished_fits: cp.finished.length, saved_at: cp.createdAt ?? new Date().toISOString() };
}

interface Waiter {
  resolve: (v: TrainingCheckpointInfo | null) => void;
  reject: (e: unknown) => void;
}

/** A training in progress: await it for the TrainingResult. */
export class TrainingRun extends Run<TrainingResult> {
  #warnings: string[] = [];
  #pausable = false;
  #pauseWanted = false;
  #waiters: Waiter[] = [];
  #resumeSignal: ((v: "resume" | "cancel") => void) | null = null;
  #info: TrainingCheckpointInfo | null = null;
  #latest: TrainingCheckpoint | null = null;
  #cancelRequested = false;
  #boundaries: number[] = [];
  #pausedCp: TrainingCheckpoint | null = null;

  /** Messages known so far (training configuration, preprocessing; the engine's at the end). */
  get warnings(): string[] {
    return [...this.#warnings];
  }

  /** The last checkpoint (null before the first one). */
  get checkpoint(): TrainingCheckpointInfo | null {
    return this.#info ? { ...this.#info } : null;
  }

  /** This training can pause and write checkpoints (No-Code's rule). */
  get pausable(): boolean {
    return this.#pausable;
  }

  /** Pause at the next checkpoint (chunk boundary): resolves with it, or null when the training ended first. */
  async pause(): Promise<TrainingCheckpointInfo | null> {
    if (!this.#pausable) throw new UnsupportedOperationError(`pause: ${PAUSE_RULE}.`, {});
    const s = this.state;
    if (s === "completed" || s === "failed" || s === "cancelled") throw new OptionError(`pause: the training is ${s}.`, { state: s });
    if (s === "paused") return this.checkpoint;
    this.#pauseWanted = true;
    if (s === "running") this.setState("pausing");
    return new Promise((resolve, reject) => this.#waiters.push({ resolve, reject }));
  }

  /** Continue a paused training from its checkpoint (the same trajectory). */
  async resume(): Promise<void> {
    if (this.state !== "paused" || !this.#resumeSignal) throw new OptionError(`resume: the training is not paused (it is ${this.state}).`, { state: this.state });
    const go = this.#resumeSignal;
    this.#resumeSignal = null;
    go("resume");
  }

  /** Cooperative (at the engine's next check); `force` stops the worker thread. A paused training is discarded (its checkpoint files stay). */
  override async cancel(options: { force?: boolean } = {}): Promise<void> {
    this.#pauseWanted = false;
    this.#cancelRequested = true;
    if (this.state === "paused" && this.#resumeSignal) {
      const stop = this.#resumeSignal;
      this.#resumeSignal = null;
      stop("cancel");
      await this.then(
        () => undefined,
        () => undefined,
      );
      return;
    }
    return super.cancel(options);
  }

  /** `model.train(…)`: starts at once; await the run for the result. */
  static start(spec: AlgorithmSpec, params: ParamValues, target: unknown, data: unknown, options: Record<string, unknown>, where: string): TrainingRun {
    const box: { run: TrainingRun | null } = { run: null };
    const run = new TrainingRun(["progress", "epoch", "log", "checkpoint", "paused", "resumed"], async (ctl) => {
      const self = box.run!;
      try {
        return await TrainingRun.#lifecycle(self, ctl, spec, params, target, data, options, where);
      } catch (err) {
        // A pause asked for never comes: tell its caller why.
        self.#settleWaiters(null, err);
        throw err;
      }
    });
    box.run = run;
    run.#pausable = isPausable(spec, params);
    return run;
  }

  static async #lifecycle(
    run: TrainingRun,
    ctl: { emit: (event: string, value: unknown) => void; setCancel: (c: (force: boolean) => void) => void; running: () => void },
    spec: AlgorithmSpec,
    params: ParamValues,
    target: unknown,
    data: unknown,
    options: Record<string, unknown>,
    where: string,
  ): Promise<TrainingResult> {
    const { emit } = ctl;
    const o = options && typeof options === "object" ? options : {};
    const { checkpoint: ckOpt, resume_from, ...trainOpts } = o;
    const ck = checkpointOptions(ckOpt, where);
    if ((ck || resume_from !== undefined) && !run.#pausable) throw new UnsupportedOperationError(`${where}: ${ck ? '"checkpoint"' : '"resume_from"'}: ${PAUSE_RULE}.`, { option: ck ? "checkpoint" : "resume_from" });
    const p = await prepareTraining(spec, params, target, data, trainOpts, where);
    refuseBlockers(p, where);
    const key = trainingKey(p.input, p.config);
    const label = `${spec.label} on ${p.train.name}`;
    let resume: TrainingCheckpoint | null = null;
    if (resume_from !== undefined && resume_from !== null) {
      resume = await readCheckpoint(resume_from, where);
      if (!resume.key) throw new CheckpointMismatchError(`${where}: This checkpoint does not say which training it belongs to.`, {});
      if (resume.key !== key) throw new CheckpointMismatchError(`${where}: This checkpoint belongs to another training: the algorithm, its settings, the data, the target, the features or the validation changed since it was saved.`, { checkpoint_key: resume.key, training_key: key });
    }
    if (ck?.directory) await fs.mkdir(ck.directory, { recursive: true }).catch((err: unknown) => Promise.reject(new FileError(`Cannot make the checkpoint folder ${ck!.directory}: ${(err as Error).message}`, { path: ck!.directory! })));
    run.#warnings.push(...p.warnings);
    for (const w of p.warnings) emit("log", w);
    const every = run.#pausable ? (ck?.every ?? 0) : 0;
    let loss: number[] | null = null;
    let writes: Promise<void> = Promise.resolve();
    let writeError: unknown = null;
    const fileOf = (cp: TrainingCheckpoint) => path.join(ck!.directory!, ck!.fileName ?? checkpointFileName(cp));
    const write = (cp: TrainingCheckpoint): Promise<string> => {
      const file = fileOf(cp);
      const w = writes.then(async () => {
        await writeAtomic(file, serializeCheckpoint(cp));
        run.#info = infoOf(cp, file);
        emit("checkpoint", run.checkpoint);
      });
      writes = w.catch((err: unknown) => {
        writeError ??= err;
      });
      return w.then(() => file);
    };
    for (;;) {
      let pausedCp: TrainingCheckpoint | null = null;
      let job: JobHandle<ExperimentResult> | null = null;
      const onCheckpoint = (raw: TrainingCheckpoint) => {
        const cp: TrainingCheckpoint = { ...raw, key, label, createdAt: new Date().toISOString() };
        run.#latest = cp;
        if (cp.partial) run.#boundaries.push(cp.partial.state.epoch);
        const st = cp.partial?.state;
        if (every > 0 && st && st.epoch % every === 0 && st.epoch < st.epochs) void write(cp).catch(() => undefined);
        else run.#info = infoOf(cp, null);
        if (run.#pauseWanted && cp.partial && !pausedCp && job) {
          run.#pauseWanted = false;
          pausedCp = cp;
          job.cancel();
        }
      };
      job = workerPool().submit<ExperimentResult>("experiment.run", { input: p.input, config: p.config, ...(run.#pausable ? { checkpoints: true, checkpointEvery: every } : {}), ...(resume ? { resume } : {}) }, {
        onProgress: (pr) => {
          if (pr.checkpoint) return onCheckpoint(pr.checkpoint as TrainingCheckpoint);
          ctl.running();
          const view: TrainingProgress = { stage: String(pr.stage ?? ""), done: Number(pr.done ?? 0), total: Number(pr.total ?? 0), ...(pr.label ? { label: String(pr.label) } : {}) };
          if (Array.isArray(pr.loss) && pr.loss.length && (!loss || pr.loss.length !== loss.length)) {
            loss = [...(pr.loss as number[])];
            emit("epoch", { epoch: loss.length, epochs: view.stage === "model" ? view.total : null, loss: loss[loss.length - 1]!, history: [...loss] });
          }
          emit("progress", view);
          p.onProgress?.(view);
        },
      });
      const current = job;
      ctl.setCancel((force) => current.cancel({ force }));
      ctl.running();
      if (run.#pauseWanted && run.state === "running") run.setState("pausing");
      let r: ExperimentResult;
      try {
        r = await job.promise;
      } catch (err) {
        if (pausedCp && isCancellation(err)) {
          // Paused: the checkpoint kept, written too when there is a folder.
          const cp: TrainingCheckpoint = pausedCp;
          run.#pausedCp = cp;
          await writes;
          if (ck?.directory) await write(cp);
          else run.#info = infoOf(cp, null);
          if (writeError) throw writeError;
          if (run.#cancelRequested) throw new CancelledError();
          run.setState("paused");
          emit("paused", run.checkpoint);
          run.#settleWaiters(run.checkpoint, null);
          const signal = await new Promise<"resume" | "cancel">((res) => (run.#resumeSignal = res));
          if (signal === "cancel") throw new CancelledError("Cancelled (the paused training was discarded).");
          resume = cp;
          run.setState("running");
          emit("resumed", { epoch: cp.partial!.state.epoch, epochs: cp.partial!.state.epochs });
          continue;
        }
        run.#settleWaiters(null, null);
        throw wrap(err);
      }
      await writes;
      if (writeError) throw writeError;
      run.#settleWaiters(null, null);
      const model = new TrainedModel(await modelFileOf(r, p, p.prep));
      // No-Code's training log: the fit, then the engine's warnings and checks.
      emit("log", t("tp.fitted", { algo: r.algorithmId, rows: r.final.nTrainRows }));
      for (const w of r.warnings) emit("log", w);
      for (const c of r.checks) emit("log", c.message);
      run.#warnings.push(...r.warnings);
      return new TrainingResult(r, p, model, loss);
    }
  }

  #settleWaiters(info: TrainingCheckpointInfo | null, err: unknown): void {
    const ws = this.#waiters.splice(0);
    for (const w of ws) (err ? w.reject(err) : w.resolve(info));
    if (!ws.length) this.#pauseWanted = false;
  }

  /** The last checkpoint object (internal, tests). */
  static latestOf(r: TrainingRun): TrainingCheckpoint | null {
    return r.#latest;
  }

  /** The checkpoint of the current pause (null when not paused), to write it where the caller chooses (the CLI). */
  static pausedCheckpointOf(r: TrainingRun): TrainingCheckpoint | null {
    return r.state === "paused" ? r.#pausedCp : null;
  }

  /** The epochs of every chunk boundary reported so far (internal, tests: the cadence). */
  static boundariesOf(r: TrainingRun): number[] {
    return [...r.#boundaries];
  }
}
