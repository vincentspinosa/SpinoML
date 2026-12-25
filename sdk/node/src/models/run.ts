/**
 * A running computation (SDK Implementation §18.7): a promise of its result with its state, events
 * and cancellation. `TrainingRun` and `SearchRun` are this; Step 9 adds pause and resume.
 */
import { CancelledError, isCancellation } from "../internal/errors";

export type RunState = "queued" | "running" | "pausing" | "paused" | "completed" | "cancelled" | "failed";
type Listener = (value: unknown) => void;

export class Run<T> implements PromiseLike<T> {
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
  on(event: string, cb: (value: never) => void): this {
    if (!this.events.includes(event)) throw new TypeError(`Unknown event "${event}" (events: ${this.events.join(", ")}).`);
    if (typeof cb !== "function") throw new TypeError("on(event, callback): the callback is a function.");
    const l = this.#listeners.get(event) ?? [];
    l.push(cb as Listener);
    this.#listeners.set(event, l);
    return this;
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

  then<A = T, B = never>(onfulfilled?: ((value: T) => A | PromiseLike<A>) | null, onrejected?: ((reason: unknown) => B | PromiseLike<B>) | null): Promise<A | B> {
    return this.#promise.then(onfulfilled, onrejected);
  }

  catch<B = never>(onrejected?: ((reason: unknown) => B | PromiseLike<B>) | null): Promise<T | B> {
    return this.#promise.catch(onrejected);
  }

  finally(cb?: (() => void) | null): Promise<T> {
    return this.#promise.finally(cb);
  }
}
