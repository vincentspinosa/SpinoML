/**
 * Guardrail: the package `package/src/**` uses the engines and the shared core, never the website: no Preact,
 * no signals, no `website/**` import, no DOM, storage, Blob or object URLs.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { purityProblems, sourceFiles } from "../helpers/purity";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

describe("package/src holds nothing of the website or of a browser", () => {
  it("package/src", () => {
    const files = sourceFiles(path.join(root, "package/src"));
    expect(files.length).toBeGreaterThan(50);
    expect(files.flatMap((f) => purityProblems(f, root))).toEqual([]);
  });
});
