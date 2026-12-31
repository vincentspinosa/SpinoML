/**
 * The engine's bytes. In the repository (tests run on the sources) they are read from build/; the
 * package build replaces this module with one that holds them (build.mjs), so that nothing is
 * looked up on disk and an application can be bundled.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const engineBytes = (): Uint8Array => fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "../../../build/spinoml-engine.wasm"));
