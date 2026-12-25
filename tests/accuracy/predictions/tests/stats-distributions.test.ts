/** Phase 3: distribution functions vs scipy.stats / scipy.special. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as st from "../../../../src/engine/stats-api";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

/** |a − b| ≤ rel · |b| (+ tiny absolute floor for exact zeros). */
function rel(a: number, b: number, tol: number): void {
  if (b === 0) expect(Math.abs(a)).toBeLessThan(1e-300);
  else expect(Math.abs(a - b) / Math.abs(b)).toBeLessThan(tol);
}

describe("stats.ts distributions vs scipy", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  it("incomplete gamma / beta, normal, t, F, χ² (CDF and SF, deep tails) and t quantiles", () => {
    const cases = {
      gam: [[0.5, 0.1], [0.5, 30], [3, 2.5], [10, 4], [10, 25], [100, 80], [100, 140], [2.5, 1e-3]],
      beta: [[0.5, 0.5, 0.3], [2, 3, 0.2], [20, 30, 0.45], [0.5, 50, 0.01], [200, 300, 0.4], [1, 1, 0.73]],
      z: [-38, -10, -3.2, -1, 0, 0.4, 2.6, 8, 37],
      t: [[-1e6, 1], [-40, 3], [-2.1, 5], [0.3, 7.5], [2.2, 30], [12, 4], [5, 1000]],
      f: [[0.5, 3, 7], [2.5, 4, 20], [40, 2, 10], [1e-3, 10, 10], [7, 30, 400]],
      chi: [[0.1, 1], [3.8, 1], [15, 5], [200, 20], [1e-4, 3], [500, 300]],
      tq: [[1e-12, 2], [1e-6, 1], [0.025, 5], [0.3, 12], [0.975, 30], [0.999, 3], [1 - 1e-9, 8], [0.6, 1e5]],
    };
    const ref = pyRef<Record<string, number[]>>(
      py("predictions/stats-distributions/01.py"),
      cases,
    );
    cases.gam.forEach(([a, x], i) => {
      rel(st.gammaP(ex, a!, x!), ref.gp![i]!, 1e-11);
      rel(st.gammaQ(ex, a!, x!), ref.gq![i]!, 1e-11);
    });
    cases.beta.forEach(([a, b, x], i) => rel(st.betaInc(ex, a!, b!, x!), ref.bi![i]!, 1e-10));
    cases.z.forEach((z, i) => {
      rel(st.normCdf(ex, z), ref.nc![i]!, 1e-12);
      rel(st.normSf(ex, z), ref.ns![i]!, 1e-12);
    });
    cases.t.forEach(([t, d], i) => {
      rel(st.tCdf(ex, t!, d!), ref.tc![i]!, 1e-10);
      rel(st.tSf(ex, t!, d!), ref.ts![i]!, 1e-10);
    });
    cases.f.forEach(([f, a, b], i) => {
      rel(st.fCdf(ex, f!, a!, b!), ref.fc![i]!, 1e-10);
      rel(st.fSf(ex, f!, a!, b!), ref.fs![i]!, 1e-10);
    });
    cases.chi.forEach(([x, k], i) => {
      rel(st.chi2Cdf(ex, x!, k!), ref.cc![i]!, 1e-11);
      rel(st.chi2Sf(ex, x!, k!), ref.cs![i]!, 1e-11);
    });
    cases.tq.forEach(([p, d], i) => rel(st.tPpf(ex, p!, d!), ref.tq![i]!, 1e-10));
  });
});
