/**
 * Guardrail (SDK Implementation, Step 1 B): the shared application core `src/app-core/**` is used
 * by the website AND by the Node.js SDK, so it must stay free of UI code and browser-only APIs:
 * no Preact, no signals, no `src/ui/**` import, no DOM, storage, Blob or object URLs.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { purityProblems, sourceFiles } from "../helpers/purity";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

describe("src/app-core is UI-free and browser-free", () => {
  it("imports no UI code and uses no browser-only API", () => {
    const files = sourceFiles(path.join(root, "src/app-core"));
    const problems = files.flatMap((f) => purityProblems(f, root));
    expect(problems).toEqual([]);
  });

  it("the dataset layer the SDK reuses (src/dataset) is UI-free and browser-free too", () => {
    const problems = sourceFiles(path.join(root, "src/dataset")).flatMap((f) => purityProblems(f, root));
    expect(problems).toEqual([]);
  });
});
