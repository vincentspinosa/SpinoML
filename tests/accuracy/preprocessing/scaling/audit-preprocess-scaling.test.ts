/**
 * Audit 1 corrections (SCALE-01/05): constant columns and zero-norm rows
 * must match scikit-learn (StandardScaler, MinMaxScaler, RobustScaler,
 * Normalizer).
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as pre from "../../../../src/engine/preprocess-api";
import { maxAbsDiff, pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

const SKLEARN = py("preprocessing/audit-preprocess-scaling/01.py");

describe("Scaling edge cases vs sklearn", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  // Column 0 varies, column 1 is constant (7), row 2 is all zeros for Normalizer.
  const rows = [
    [1, 7],
    [4, 7],
    [0, 0],
    [10, 7],
  ];
  const colA = rows.map((r) => r[0]!);
  const colB = [7, 7, 7, 7];
  const all = [true, true, true, true];

  it("standard / min-max / robust on a constant column = sklearn (centred, not left unchanged)", () => {
    const ref = pyRef<{ standard: number[]; minmax: number[]; robust: number[] }>(
      SKLEARN,
      { X: colB.map((v, i) => [colA[i], v]) },
    );
    const col = (flat: number[], j: number) => flat.filter((_, i) => i % 2 === j);

    const s = pre.fitStandard(ex, colB, all);
    const so = pre.transformCenterScale(ex, colB, all, s.params[0]!, s.params[1]!);
    expect(maxAbsDiff(so.values, col(ref.standard, 1))).toBeLessThan(1e-12);

    const m = pre.fitMinMax(ex, colB, all);
    const mo = pre.transformMinMax(ex, colB, all, m.params[0]!, m.params[1]!, -1, 1);
    expect(maxAbsDiff(mo.values, col(ref.minmax, 1))).toBeLessThan(1e-12);

    const r = pre.fitRobust(ex, colB, all);
    const ro = pre.transformCenterScale(ex, colB, all, r.params[0]!, r.params[1]!);
    expect(maxAbsDiff(ro.values, col(ref.robust, 1))).toBeLessThan(1e-12);

    // Non-constant column unchanged behaviour still matches too.
    const s2 = pre.fitStandard(ex, colA, all);
    const so2 = pre.transformCenterScale(ex, colA, all, s2.params[0]!, s2.params[1]!);
    expect(maxAbsDiff(so2.values, col(ref.standard, 0))).toBeLessThan(1e-12);
  });

  it("row L2 normalizer leaves a zero row unchanged (sklearn Normalizer)", () => {
    const ref = pyRef<{ l2: number[] }>(SKLEARN, { X: rows });
    const out = pre.transformRowL2(ex, rows.flat(), rows.flat().map(() => true), 4, 2);
    expect(maxAbsDiff(out.values, ref.l2)).toBeLessThan(1e-12);
  });
});
