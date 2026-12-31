/**
 * The Wasm engine in Node: the package's engine (or the file given to `SpinoML.configure`),
 * compiled once per process and instantiated once per thread, with a smoke check.
 */
import fs from "node:fs/promises";
import { engineIdentity } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { EngineError } from "../internal/errors";
import { startEngine } from "./start";

/** Where the engine and the worker program are read, when not from the package itself. */
export const runtimeFiles: { enginePath: string | null; workerPath: string | null } = { enginePath: null, workerPath: null };

const HELP = "Check the path given to SpinoML.configure, or remove it: the package holds its own files. See https://spinoml.com/#/docs/integrate/bundlers";

export async function readRuntimeFile(p: string, what: string): Promise<Uint8Array<ArrayBuffer>> {
  try {
    return new Uint8Array(await fs.readFile(p));
  } catch (err) {
    throw new EngineError(`The ${what} could not be read (${p}). ${HELP}`, { causes: [String((err as Error).message ?? err)], path: p }, { cause: err });
  }
}

let compiling: Promise<WebAssembly.Module> | null = null;
let loading: Promise<EngineExports> | null = null;
let loaded: EngineExports | null = null;

/** The compiled engine (compiled on first use; the worker threads receive it). */
export function engineModule(): Promise<WebAssembly.Module> {
  if (!compiling) {
    compiling = (async () => {
      const bytes = runtimeFiles.enginePath ? await readRuntimeFile(runtimeFiles.enginePath, "computation engine") : (await import("../embedded/engine")).engineBytes();
      try {
        return await WebAssembly.compile(bytes as Uint8Array<ArrayBuffer>);
      } catch (err) {
        throw new EngineError("The computation engine could not be compiled.", { causes: [String((err as Error).message ?? err)] }, { cause: err });
      }
    })();
    compiling.catch(() => {
      compiling = null;
    });
  }
  return compiling;
}

/** Other runtime files were configured: the next computation reads them. */
export function resetEngine(): void {
  compiling = loading = loaded = null;
}

/** The engine of this thread (loaded on first use). Throws EngineError with the causes. */
export function loadEngine(): Promise<EngineExports> {
  if (!loading) {
    const mine: Promise<EngineExports> = engineModule().then(startEngine);
    loading = mine;
    mine.then(
      (exports) => {
        if (loading === mine) loaded = exports;
      },
      () => {
        if (loading === mine) loading = null;
      },
    );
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
