/**
 * Guardrail (SDK Implementation, Step 1 B): the Node.js SDK `sdk/node/src/**` reuses the engines and
 * the shared core, never the website's UI: no Preact, no signals, no `src/ui/**` import, no DOM,
 * storage, Blob or object URLs.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { purityProblems, sourceFiles } from "../helpers/purity";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

describe("sdk/node/src imports no UI code", () => {
  it("imports no UI code and uses no browser-only API", () => {
    const files = sourceFiles(path.join(root, "sdk/node/src"));
    const problems = files.flatMap((f) => purityProblems(f, root));
    expect(problems).toEqual([]);
  });
});
