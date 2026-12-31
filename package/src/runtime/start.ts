/** Instantiates the compiled engine in this thread (the main thread and each worker thread). */
import { instantiateEngine } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { EngineError } from "../internal/errors";

export async function startEngine(module: WebAssembly.Module): Promise<EngineExports> {
  const status = await instantiateEngine(module);
  if (!status.ok) throw new EngineError("The computation engine could not start.", { causes: status.causes });
  return status.exports;
}
