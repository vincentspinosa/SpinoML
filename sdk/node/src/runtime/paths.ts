/**
 * Where the SDK's runtime files are: the Wasm engine and the worker entry. In the published
 * package they are in dist/ (dist/engine/spinoml-engine.wasm, dist/runtime/worker-host.js), and
 * the module asking may be dist/index.js or a shared chunk in dist/chunks/. In the repository
 * (tests run on the sources), the engine is build/spinoml-engine.wasm and the worker is the built
 * sdk/node/dist/runtime/worker-host.js.
 */
import fs from "node:fs";
import { fileURLToPath } from "node:url";

function first(candidates: readonly string[], base: string): string | null {
  for (const c of candidates) {
    const p = fileURLToPath(new URL(c, base));
    if (fs.existsSync(p)) return p;
  }
  return null;
}

export function wasmPath(base: string = import.meta.url): string | null {
  return first(["./engine/spinoml-engine.wasm", "../engine/spinoml-engine.wasm", "../../../../build/spinoml-engine.wasm"], base);
}

export function workerPath(base: string = import.meta.url): string | null {
  return first(["./runtime/worker-host.js", "../runtime/worker-host.js", "./worker-host.js", "../../dist/runtime/worker-host.js"], base);
}

/** The tutorial dataset (dist/assets in the package; src/assets in the repository). */
export function tutorialPath(base: string = import.meta.url): string | null {
  return first(["./assets/breast-cancer-dataset.csv", "../assets/breast-cancer-dataset.csv", "../../../../src/assets/breast-cancer-dataset.csv"], base);
}

/** The chart palette (dist/assets/palette.css in the package; src/styles/palette.css in the repository). */
export function palettePath(base: string = import.meta.url): string | null {
  return first(["./assets/palette.css", "../assets/palette.css", "../../../../src/styles/palette.css"], base);
}
