/** Phase 3: bootstrap (percentile / BCa), Wilson interval, p-value adjustment. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import * as st from "../../../../src/engine/stats-api";
import { maxAbsDiff, pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("bootstrap and interval kernels", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  // Non-round, right-skewed values: with round data many resampled means tie
  // with the estimate in exact arithmetic, and summation-order noise then
  // decides #(θ* < θ̂) differently in JS and NumPy (same formula, different z0).
  const data = Array.from({ length: 20 }, (_, i) => Math.exp(Math.sin(1.7 * i + 0.3) * 1.3) + Math.sqrt(i) / 7);
  const mean = (idx: Int32Array) => {
    let s = 0;
    for (const i of idx) s += data[i]!;
    return s / idx.length;
  };

  it("index stream: seeded, in range, batches concatenate to the same sequence", () => {
    const one = [...st.bootstrapIndexBatches(ex, 20, 50, 7n)].map((a) => Array.from(a));
    const small = [...st.bootstrapIndexBatches(ex, 20, 50, 7n, 60)].map((a) => Array.from(a)); // 3 per batch
    const other = [...st.bootstrapIndexBatches(ex, 20, 50, 8n)].map((a) => Array.from(a));
    expect(small).toEqual(one);
    expect(other).not.toEqual(one);
    expect(one.flat().every((i) => i >= 0 && i < 20)).toBe(true);
    // Uses its own stream: unaffected by other streams' use in between.
    expect(new Set(one.flat()).size).toBeGreaterThan(15);
  });

  it("percentile and BCa intervals = scipy's formulas on the same resamples", () => {
    const pct = st.bootstrapInterval(ex, data.length, mean, { method: "percentile", nResamples: 999, seed: 3n });
    const bca = st.bootstrapInterval(ex, data.length, mean, { method: "bca", nResamples: 999, seed: 3n });
    expect(bca.distribution).toEqual(pct.distribution);
    const ref = pyRef<{ pct: number[]; bca: number[]; a: number }>(
      py("predictions/stats-bootstrap/01.py"),
      { x: data, tb: bca.distribution },
    );
    expect(maxAbsDiff([pct.low, pct.high], ref.pct)).toBeLessThan(1e-12);
    expect(maxAbsDiff([bca.low, bca.high], ref.bca)).toBeLessThan(1e-10);
    expect(Math.abs(bca.acceleration! - ref.a)).toBeLessThan(1e-12);
    expect(bca.estimate).toBeCloseTo(data.reduce((a, b) => a + b) / data.length, 12);
    // Right-skewed data: BCa shifts the interval to the right of the percentile one.
    expect(bca.high).toBeGreaterThan(pct.high);
  });

  it("Wilson interval and BH / Bonferroni adjustment = statsmodels", () => {
    const p = [0.001, 0.04, 0.03, 0.2, 0.012, 0.5, 0.049, 0.0001];
    const ref = pyRef<{ w: number[][]; bh: number[]; bo: number[] }>(
      py("predictions/stats-bootstrap/02.py"),
      { p },
    );
    const cases: Array<[number, number, number]> = [[0, 10, 0.95], [7, 10, 0.95], [45, 1000, 0.95], [10, 10, 0.95], [3, 40, 0.9]];
    cases.forEach(([k, n, cl], i) => expect(maxAbsDiff(st.wilsonInterval(ex, k, n, cl), ref.w[i]!)).toBeLessThan(1e-12));
    const bh = st.adjustPValues(ex, p, "bh");
    expect(maxAbsDiff(bh.adjusted, ref.bh)).toBeLessThan(1e-15);
    expect(bh.reject).toEqual(ref.bh.map((v) => v <= 0.05));
    expect(maxAbsDiff(st.adjustPValues(ex, p, "bonferroni").adjusted, ref.bo)).toBeLessThan(1e-15);
  });
});
