/**
 * Application store (UI plan U1.1, 2.2): signals per domain. Pages hold no business state.
 * Until the pages are rebuilt (U5–U11), the pre-shell pages keep their own state objects in
 * `legacy`; the shell owns them so that navigating away and back keeps everything.
 */
import { signal } from "@preact/signals";
import type { EngineExports } from "../../engine/types";

export type WasmState = { ok: true; exports: EngineExports } | { ok: false; causes: string[] } | null;

/** Engine status: null while it starts. */
export const wasm = signal<WasmState>(null);

/** Bumped when a session or project replaced the data (pages that cache it redraw). */
export const legacyRevision = signal(0);

export function wasmExports(): EngineExports | null {
  const w = wasm.value;
  return w && w.ok ? w.exports : null;
}

