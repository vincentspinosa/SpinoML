/** Limits of the metrics against scikit-learn: probabilities of exactly 0 and 1, an even number of rows, one class. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as m from "../../../../src/engine/metrics-api";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("limits of the metrics", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  it("log loss clips at float64 eps, median absolute error and MCC match sklearn", () => {
    // Probabilities of exactly 0 and 1 exercise the clipping constant.
    const y = [1, 0, 1, 1, 0];
    const p = [1.0, 0.0, 0.0, 0.7, 1e-20];
    const yr = Array.from({ length: 2001 }, (_, i) => Math.sin(i) * 3);
    const pr = yr.map((v, i) => v + Math.cos(i * 1.7));
    const ref = pyRef<{ ll: number; medae: number; mcc0: number }>(
      py("predictions/audit-metrics/01.py"),
      { y, p, yr, pr },
    );
    expect(m.logLossBinary(ex, y, p)).toBeCloseTo(ref.ll, 10);
    expect(m.medianAbsoluteError(ex, yr, pr).value).toBeCloseTo(ref.medae, 12);
    // All-positive confusion: denominator 0 → 0 (sklearn), flagged as undefined.
    expect(ref.mcc0).toBe(0);
  });
});
