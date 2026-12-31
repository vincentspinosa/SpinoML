/** The sampling of rows: its factory values, and those of the operation. */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  FACTORY_SAMPLE,
} from "../../src/preprocessing/ops/sampling";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { getOperation } from "../../src/pipeline/registry";
import { defaultsOf } from "../../src/core/params";
import "../../src/pipeline/ops";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);


describe("sampling", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("exposes fixed factory defaults", () => {
    expect(FACTORY_SAMPLE.fraction).toBe(0.1);
    expect(FACTORY_SAMPLE.minRows).toBe(1);
    expect(FACTORY_SAMPLE.seed).toBe(0n);
    expect(FACTORY_SAMPLE.withReplacement).toBe(false);
  });
});

describe("the factory defaults are those of the operations", () => {
  it("sample_rows starts with the factory fraction and seed", () => {
    const d = defaultsOf(getOperation("sample_rows").params);
    expect(d.fraction).toBe(FACTORY_SAMPLE.fraction);
    expect(String(d.seed)).toBe("0");
    expect(d.mode).toBe("fraction");
  });
});
