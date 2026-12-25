/** Phase 3: hypothesis tests, correlation tests, VIF vs scipy.stats / statsmodels. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as st from "../../../../src/engine/stats-api";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
/** Approximately normal draws (sum of 12 uniforms − 6). */
function gaussish(r: () => number): number {
  let s = 0;
  for (let i = 0; i < 12; i++) s += r();
  return s - 6;
}
function close(a: number, b: number, tol: number): void {
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
}

describe("stats.ts tests vs scipy / statsmodels", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  const r = rng(42);
  const samples: Record<string, number[]> = {
    n3: [1.2, 3.4, 2.0],
    n5: [2.1, 3.3, 0.4, 5.5, 1.0],
    n9: Array.from({ length: 9 }, () => gaussish(r)),
    n11: Array.from({ length: 11 }, () => Math.exp(gaussish(r))),
    n40: Array.from({ length: 40 }, () => gaussish(r)),
    n200skew: Array.from({ length: 200 }, () => Math.exp(0.8 * gaussish(r))),
    n1500: Array.from({ length: 1500 }, () => gaussish(r) + 0.2 * r()),
    ties: [1, 1, 2, 2, 2, 3, 4, 4, 5, 6, 6, 6, 7, 8, 9, 9],
  };

  it("Shapiro–Wilk, D'Agostino K², Jarque–Bera = scipy; Anderson–Darling, Lilliefors = statsmodels", () => {
    const ref = pyRef<Record<string, Record<string, number[]>>>(
      py("predictions/stats-tests/01.py"),
      samples,
    );
    for (const [k, x] of Object.entries(samples)) {
      const R = ref[k]!;
      const sw = st.shapiroWilk(ex, x);
      close(sw.statistic, R.sw![0]!, 1e-6); // scipy swilk runs in float32
      close(sw.pValue, R.sw![1]!, 2e-5);
      const jb = st.jarqueBera(ex, x);
      close(jb.statistic, R.jb![0]!, 1e-10);
      close(jb.pValue, R.jb![1]!, 1e-10);
      if (R.k2) {
        const k2 = st.dagostinoK2(ex, x);
        close(k2.statistic, R.k2[0]!, 1e-10);
        close(k2.pValue, R.k2[1]!, 1e-10);
        const ad = st.andersonDarling(ex, x);
        close(ad.statistic, R.ad![0]!, 1e-10);
        close(ad.pValue, R.ad![1]!, 1e-10);
      }
      if (R.lf) {
        const lf = st.lilliefors(ex, x);
        close(lf.statistic, R.lf[0]!, 1e-12);
        if (!lf.pValueIsUpperRange) close(lf.pValue, R.lf[1]!, 1e-10);
        else expect(R.lf[1]!).toBeGreaterThan(0.09); // statsmodels falls back to its table above 0.1
      }
    }
    // The skewed sample must be clearly rejected by every test.
    expect(st.shapiroWilk(ex, samples.n200skew!).pValue).toBeLessThan(1e-6);
    expect(st.lilliefors(ex, samples.n200skew!).pValueIsUpperRange).toBe(false);
  });

  it("Durbin–Watson, Breusch–Pagan (Koenker) and VIF = statsmodels", () => {
    const m = 120;
    const X: number[] = [];
    const e: number[] = [];
    let prev = 0;
    for (let i = 0; i < m; i++) {
      const a = gaussish(r);
      const b = 0.7 * a + 0.5 * gaussish(r);
      const c = gaussish(r);
      X.push(a, b, c);
      prev = 0.5 * prev + (1 + Math.abs(a)) * gaussish(r); // autocorrelated, heteroscedastic
      e.push(prev);
    }
    const ref = pyRef<{ dw: number; bp: number[]; vif: number[] }>(
      py("predictions/stats-tests/02.py"),
      { X, e },
    );
    close(st.durbinWatson(ex, e), ref.dw, 1e-12);
    const bp = st.breuschPagan(ex, e, X, 3);
    close(bp.statistic, ref.bp[0]!, 1e-9);
    close(bp.pValue, ref.bp[1]!, 1e-9);
    const v = st.vif(ex, X, 3);
    v.forEach((vj, j) => close(vj, ref.vif[j]!, 1e-9));
    expect(st.vif(ex, [1, 2, 2, 4, 3, 6, 4, 8.0000001, 5, 10], 2)[0]!).toBeGreaterThan(1e10);
  });

  it("Pearson, Spearman, Kendall τ-b (ties), point-biserial, Cramér's V = scipy", () => {
    const n = 60;
    const x: number[] = [];
    const y: number[] = [];
    const g: number[] = [];
    for (let i = 0; i < n; i++) {
      const a = Math.round(4 * gaussish(r)) / 2; // ties
      x.push(a);
      y.push(Math.round(2 * (0.4 * a + gaussish(r))));
      g.push(i % 3 === 0 ? 1 : 0);
    }
    const table = [
      [12, 5, 9],
      [3, 14, 6],
      [7, 2, 11],
      [4, 8, 1],
    ];
    const ref = pyRef<Record<string, number[]>>(
      py("predictions/stats-tests/03.py"),
      { x, y, g, T: table },
    );
    const pe = st.pearsonTest(ex, x, y);
    close(pe.coefficient, ref.pe![0]!, 1e-12);
    close(pe.pValue, ref.pe![1]!, 1e-9);
    const sp = st.spearmanTest(ex, x, y);
    close(sp.coefficient, ref.sp![0]!, 1e-12);
    close(sp.pValue, ref.sp![1]!, 1e-9);
    const kt = st.kendallTauB(ex, x, y);
    close(kt.coefficient, ref.kt![0]!, 1e-12);
    close(kt.pValue, ref.kt![1]!, 1e-9);
    const pb = st.pointBiserialTest(ex, g, y);
    close(pb.coefficient, ref.pb![0]!, 1e-12);
    close(pb.pValue, ref.pb![1]!, 1e-9);
    const cv = st.cramersV(ex, table);
    close(cv.v, ref.cv![0]!, 1e-12);
    close(cv.chi2, ref.cv![1]!, 1e-12);
    close(cv.pValue, ref.cv![2]!, 1e-10);
    expect(st.rankAverage(ex, x)).toEqual(ref.rk);
  });

  it("Kendall τ-b on a large sample matches the O(n²) definition", () => {
    const n = 3000;
    const x = Array.from({ length: n }, () => Math.round(10 * r()));
    const y = x.map((v) => Math.round(v + 6 * r()));
    const ref = pyRef<{ tau: number; p: number }>(
      py("predictions/stats-tests/04.py"),
      { x, y },
    );
    const kt = st.kendallTauB(ex, x, y);
    close(kt.coefficient, ref.tau, 1e-12);
    if (ref.p > 1e-290) close(kt.pValue, ref.p, 1e-7);
    else expect(kt.pValue).toBeLessThan(1e-290);
    expect(kt.z).toBeGreaterThan(30); // strongly associated: tiny p
  });
});
