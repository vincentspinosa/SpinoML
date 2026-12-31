/**
 * Guardrail: `src/workflow/**` and `src/dataset/**` are used by the package, so they stay free of the
 * website's code and of browser-only APIs: no Preact, no signals, no `website/**` import, no DOM, storage, Blob
 * or object URLs.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { purityProblems, sourceFiles } from "../helpers/purity";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

describe("the code that the package uses holds nothing of the website or of a browser", () => {
  it("src/workflow", () => {
    const files = sourceFiles(path.join(root, "src/workflow"));
    expect(files.length).toBeGreaterThan(10);
    expect(files.flatMap((f) => purityProblems(f, root))).toEqual([]);
  });

  it("src/dataset", () => {
    const files = sourceFiles(path.join(root, "src/dataset"));
    expect(files.length).toBeGreaterThan(3);
    expect(files.flatMap((f) => purityProblems(f, root))).toEqual([]);
  });
});
