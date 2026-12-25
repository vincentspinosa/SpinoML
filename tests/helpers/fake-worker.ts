/** A Worker stand-in running `attachWorker` in-process; messages are structured-cloned like postMessage. */
import { attachWorker, type WorkerRequest, type WorkerResponse, type WorkerScopeLike } from "../../src/workers/engine-worker";
import { instantiateEngine } from "../../src/engine/load";

export class FakeWorker {
  onmessage: ((ev: MessageEvent<WorkerResponse>) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  terminated = false;
  private scope: WorkerScopeLike;
  constructor(instantiate = instantiateEngine) {
    this.scope = {
      onmessage: null,
      postMessage: (m) => {
        const copy = structuredClone(m);
        setTimeout(() => {
          if (!this.terminated) this.onmessage?.({ data: copy } as MessageEvent<WorkerResponse>);
        }, 0);
      },
    };
    attachWorker(this.scope, instantiate);
  }
  postMessage(m: WorkerRequest) {
    if (this.terminated) return;
    const copy = structuredClone(m);
    setTimeout(() => {
      if (!this.terminated) this.scope.onmessage?.({ data: copy } as MessageEvent<WorkerRequest>);
    }, 0);
  }
  terminate() {
    this.terminated = true;
  }
}
