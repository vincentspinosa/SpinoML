/**
 * A running computation: a promise of its result with its state, events
 * and cancellation. `TrainingRun` and `SearchRun` are this; `training-run.ts` adds pause and resume.
 */
import { CancelledError, isCancellation } from "../internal/errors";
import type { TrainingProgress } from "./train";
import type { TrainingCheckpointInfo } from "./training-run";

export type RunState = "queued" | "running" | "pausing" | "paused" | "completed" | "cancelled" | "failed";
type Listener = (value: unknown) => void;

/** What `on` gives for each event of a training. */
export interface TrainingEvents {
  /** Each step of the work. */
  progress: TrainingProgress;
  /** The end of an epoch (neural networks). `epochs`: the number asked for (null when it is not known). */
  epoch: { epoch: number; epochs: number | null; loss: number; history: number[] };
  /** A message: warnings, what was fitted. */
  log: string;
  /** A checkpoint was made. */
  checkpoint: TrainingCheckpointInfo;
  paused: TrainingCheckpointInfo;
  resumed: { epoch: number; epochs: number };
}

export class Run<T, Events extends object = { progress: TrainingProgress }> implements PromiseLike<T> {
  #state: RunState = "queued";
  #listeners = new Map<string, Listener[]>();
  #promise: Promise<T>;
  #cancel: ((force: boolean) => void) | null = null;
  #cancelAsked: { force: boolean } | null = null;
  protected readonly events: readonly string[];

  /** `start` runs the work: it gets `emit` for events and `setCancel` for the job's cancellation. */
  constructor(events: readonly string[], start: (ctl: { emit: (event: string, value: unknown) => void; setCancel: (c: (force: boolean) => void) => void; running: () => void }) => Promise<T>) {
    this.events = events;
    this.#promise = Promise.resolve()
      .then(() =>
        start({
          emit: (e, v) => this.emit(e, v),
          setCancel: (c) => {
            this.#cancel = c;
            if (this.#cancelAsked) c(this.#cancelAsked.force);
          },
          running: () => {
            if (this.#state === "queued") this.#state = "running";
          },
        }),
      )
      .then(
        (v) => {
          if (this.#cancelAsked && !this.#cancel) throw new CancelledError();
          this.#state = "completed";
          return v;
        },
        (err: unknown) => {
          this.#state = isCancellation(err) || err instanceof CancelledError ? "cancelled" : "failed";
          throw err;
        },
      );
    // A run nobody awaits must not crash the process with an unhandled rejection.
    this.#promise.catch(() => undefined);
  }

  get state(): RunState {
    return this.#state;
  }

  protected setState(s: RunState): void {
    this.#state = s;
  }

  /** Listen to an event of the run. */
  on<K extends keyof Events & string>(event: K, callback: (value: Events[K]) => void): this {
    if (!this.events.includes(event)) throw new TypeError(`Unknown event "${event}" (events: ${this.events.join(", ")}).`);
    if (typeof callback !== "function") throw new TypeError("on(event, callback): the callback is a function.");
    const l = this.#listeners.get(event) ?? [];
    l.push(callback as Listener);
    this.#listeners.set(event, l);
    return this;
  }

  /** Stop when the signal is aborted (the run then rejects with CancelledError). */
  protected follow(signal: AbortSignal | undefined): void {
    if (!signal) return;
    const stop = () => void this.cancel();
    if (signal.aborted) return stop();
    signal.addEventListener("abort", stop, { once: true });
    const off = () => signal.removeEventListener("abort", stop);
    this.#promise.then(off, off);
  }

  /** The progress of the run, until it ends: `for await (const progress of run)`. It throws if the run fails. */
  async *[Symbol.asyncIterator](): AsyncGenerator<TrainingProgress, void, undefined> {
    const waiting: TrainingProgress[] = [];
    let wake: (() => void) | null = null;
    let ended = this.#state === "completed" || this.#state === "failed" || this.#state === "cancelled";
    const ring = () => {
      wake?.();
      wake = null;
    };
    const listener = (p: unknown) => {
      waiting.push(p as TrainingProgress);
      ring();
    };
    const end = () => {
      ended = true;
      ring();
    };
    this.#listeners.set("progress", [...(this.#listeners.get("progress") ?? []), listener]);
    this.#promise.then(end, end);
    try {
      for (;;) {
        while (waiting.length) yield waiting.shift()!;
        if (ended) break;
        await new Promise<void>((r) => (wake = r));
      }
    } finally {
      this.#listeners.set("progress", (this.#listeners.get("progress") ?? []).filter((l) => l !== listener));
    }
    await this.#promise;
  }

  protected emit(event: string, value: unknown): void {
    for (const cb of this.#listeners.get(event) ?? []) {
      try {
        cb(value);
      } catch {
        // A failing listener does not stop the run.
      }
    }
  }

  /** Cooperative (at the engine's next check); `force` stops the worker thread running it. The run rejects with CancelledError. */
  async cancel(options: { force?: boolean } = {}): Promise<void> {
    if (this.#state === "completed" || this.#state === "failed" || this.#state === "cancelled") return;
    const force = !!options.force;
    this.#cancelAsked = { force };
    this.#cancel?.(force);
    await this.#promise.then(
      () => undefined,
      () => undefined,
    );
  }

  then<A = T, B = never>(onResult?: ((value: T) => A | PromiseLike<A>) | null, onError?: ((reason: any) => B | PromiseLike<B>) | null): Promise<A | B> {
    return this.#promise.then(onResult, onError);
  }

  catch<B = never>(onError?: ((reason: any) => B | PromiseLike<B>) | null): Promise<T | B> {
    return this.#promise.catch(onError);
  }

  finally(callback?: (() => void) | null): Promise<T> {
    return this.#promise.finally(callback);
  }
}
