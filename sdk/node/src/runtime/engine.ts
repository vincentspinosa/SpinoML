/**
 * The Wasm engine in Node (SDK Implementation, Step 4 C T1): the same binary as the website's,
 * read from disk and instantiated with the website's `instantiateEngine` (smoke check included),
 * once per thread.
 */
import fs from "node:fs/promises";
import { engineIdentity, instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { EngineError } from "../internal/errors";
import { wasmPath } from "./paths";

let loading: Promise<EngineExports> | null = null;
let loaded: EngineExports | null = null;

/** The engine of this thread (loaded on first use). Throws EngineError with the causes. */
export function loadEngine(): Promise<EngineExports> {
  if (!loading) {
    loading = (async () => {
      const p = wasmPath();
      if (!p) throw new EngineError("The computation engine file (spinoml-engine.wasm) is missing from the package.", { causes: ["dist/engine/spinoml-engine.wasm not found"] });
      let bytes: Uint8Array<ArrayBuffer>;
      try {
        bytes = new Uint8Array(await fs.readFile(p));
      } catch (err) {
        throw new EngineError(`The computation engine file could not be read (${p}).`, { causes: [String((err as Error).message ?? err)], path: p }, { cause: err });
      }
      const status = await instantiateEngine(bytes);
      if (!status.ok) throw new EngineError("The computation engine could not start.", { causes: status.causes });
      loaded = status.exports;
      return status.exports;
    })();
    loading.catch(() => {
      loading = null;
    });
  }
  return loading;
}

/** The engine of this thread, already loaded (synchronous getters: profile, correlations). */
export function engineNow(): EngineExports {
  if (!loaded) throw new EngineError("The computation engine is not loaded yet: await SpinoML.ready() or load a dataset first.", { causes: ["engine not loaded"] });
  return loaded;
}

/** The loaded engine's identity, or null before it is loaded. */
export function loadedEngineIdentity(): string | null {
  return loaded ? engineIdentity(loaded) : null;
}
