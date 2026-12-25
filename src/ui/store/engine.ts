/** Engine start and retry (audit 1.5): main.tsx registers how to start it; blocked pages offer Retry. */
import { signal } from "@preact/signals";
import { setJobClient } from "../jobs";

let starter: (() => Promise<void>) | null = null;
export const engineRetrying = signal(false);

export function setEngineStarter(fn: () => Promise<void>): void {
  starter = fn;
}

/** Start the engine again (page thread, and a fresh background worker on the next job). */
export async function retryEngine(): Promise<void> {
  if (!starter || engineRetrying.value) return;
  engineRetrying.value = true;
  try {
    setJobClient(null);
    await starter();
  } finally {
    engineRetrying.value = false;
  }
}
