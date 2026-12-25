/**
 * The Wasm bytes (base64) and the worker source embedded by the build (`define`). esbuild pastes a
 * define at every place it is written, so each is written exactly ONCE, here (a 2 MB worker
 * source pasted twice doubled the page). Outside the build (tests) they are empty.
 */
declare const __SPINOM_WASM_BASE64__: string;
declare const __SPINOM_WORKER_SOURCE__: string;
declare const __SPINOM_TUTORIAL_CSV__: string;
declare const __SPINOM_VALIDATION__: unknown;

function wasmBase64(): string {
  try {
    return __SPINOM_WASM_BASE64__;
  } catch {
    return "";
  }
}

function workerSource(): string {
  try {
    return __SPINOM_WORKER_SOURCE__;
  } catch {
    return "";
  }
}

function tutorialCsv(): string {
  try {
    return __SPINOM_TUTORIAL_CSV__;
  } catch {
    return "";
  }
}

export const WASM_BASE64: string = wasmBase64();
/** The tutorial dataset [D20]: Breast Cancer Wisconsin (Diagnostic), UCI, CC BY 4.0 (about 125 KB). */
export const TUTORIAL_CSV: string = tutorialCsv();
export const WORKER_SOURCE: string = workerSource();

function validation(): unknown {
  try {
    return __SPINOM_VALIDATION__;
  } catch {
    return null;
  }
}
/** Accuracy against reference libraries (validation/summary.json, trimmed) [D18]; null outside the build. */
export const VALIDATION_SUMMARY: unknown = validation();
