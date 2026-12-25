/**
 * Mount Preact components in Vitest (UI plan U0). Use in files that start with
 * `// @vitest-environment jsdom`. Every update runs inside `act`, so effects have run on return.
 */
import { render, type ComponentChild } from "preact";
import { act } from "preact/test-utils";

export interface Mounted {
  el: HTMLElement;
  /** Run a change (signal update, click) and flush Preact's work. */
  act(fn: () => void | Promise<void>): Promise<void>;
  unmount(): void;
}

export function mount(vnode: ComponentChild): Mounted {
  const el = document.createElement("div");
  document.body.appendChild(el);
  act(() => {
    render(vnode, el);
  });
  return {
    el,
    async act(fn) {
      await act(async () => {
        await fn();
      });
    },
    unmount() {
      act(() => {
        render(null, el);
      });
      el.remove();
    },
  };
}

/** Wait until `pred` holds (polling, for async work outside `act`). */
export async function until(pred: () => boolean, ms = 2000): Promise<void> {
  const t0 = Date.now();
  while (!pred()) {
    if (Date.now() - t0 > ms) throw new Error("until: timed out");
    await new Promise((r) => setTimeout(r, 10));
  }
}
