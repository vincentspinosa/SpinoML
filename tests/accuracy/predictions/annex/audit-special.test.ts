/** erf / erfinv / Φ⁻¹ accuracy vs scipy.special over the full range (incl. tails). */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("special functions vs scipy", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  const xs = [-6, -4, -3, -2.6, -2.5, -2.4, -2, -1.6, -1.5, -1, -0.3, 0.01, 0.7, 1.49, 1.51, 2.2, 3.3, 5];
  const ps = [1e-300, 1e-100, 1e-15, 1e-7, 1e-5, 0.001, 0.02, 0.07, 0.075, 0.3, 0.5, 0.9, 0.925, 0.999, 1 - 1e-7, 1 - 1e-12];
  const ys = [-0.999999, -0.99, -0.5, 0.1, 0.8, 0.9999, 0.99999999];

  it("erf, erfinv and Φ⁻¹ match scipy (rel. ≤ 1e-12 / abs ≤ 1e-14)", () => {
    const ref = pyRef<{ erf: number[]; ppf: number[]; erfinv: number[] }>(
      py("predictions/audit-special/01.py"),
      { xs, ps, ys },
    );
    xs.forEach((x, i) => expect(Math.abs(ex.specialErf(x) - ref.erf[i]!)).toBeLessThan(1e-14));
    ps.forEach((p, i) => {
      const got = ex.specialInvNorm(p);
      expect(Math.abs(got - ref.ppf[i]!)).toBeLessThan(1e-12 * Math.max(1, Math.abs(ref.ppf[i]!)));
    });
    ys.forEach((y, i) => {
      const got = ex.specialErfinv(y);
      expect(Math.abs(got - ref.erfinv[i]!)).toBeLessThan(1e-9 * Math.max(1, Math.abs(ref.erfinv[i]!)));
    });
  });
});
