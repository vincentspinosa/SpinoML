/**
 * Calculations that sort all their rows, on 300,000 rows: the right value, in a short time. With a sort whose time
 * grows with the square of the number of rows, each of them would need tens of seconds.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { fitGbmRegressor } from "../../src/engine/gbm-api";
import { fitIsolationForest } from "../../src/engine/iforest-api";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const ROWS = 300_000;
/** Far above what is needed (well under one second), and far below the time of a slow sort. */
const SECONDS = 6;
let ex: EngineExports;
const X: number[] = [];
const y: number[] = [];

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  ex = s.exports;
  let seed = 12345;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  for (let i = 0; i < ROWS; i++) {
    X.push(random());
    y.push(X[i]! * 3 + random() ** 3);
  }
});

/** NumPy's percentile: on the line between the two nearest values. */
function percentile(values: readonly number[], share: number): number {
  const sorted = Float64Array.from(values).sort();
  const at = share * (sorted.length - 1);
  const low = Math.floor(at);
  return sorted[low]! + (sorted[Math.min(low + 1, sorted.length - 1)]! - sorted[low]!) * (at - low);
}

function timed<T>(run: () => T): { result: T; seconds: number } {
  const start = performance.now();
  const result = run();
  return { result, seconds: (performance.now() - start) / 1000 };
}

describe(`${ROWS.toLocaleString("en-US")} rows`, () => {
  it("gradient boosting starts from the mean, the median or the quantile of the target", () => {
    const expected = { squared_error: y.reduce((a, b) => a + b, 0) / ROWS, absolute_error: percentile(y, 0.5), huber: percentile(y, 0.5), quantile: percentile(y, 0.9) };
    for (const [loss, start] of Object.entries(expected)) {
      const { result, seconds } = timed(() => fitGbmRegressor(ex, X, y, 1, { loss: loss as keyof typeof expected, alpha: 0.9, nEstimators: 1, maxDepth: 1 }));
      expect(result.init, loss).toBeCloseTo(start, 9);
      expect(seconds, `seconds with ${loss}`).toBeLessThan(SECONDS);
    }
  });

  it("the isolation forest finds the limit of a given share of anomalies", () => {
    const { result, seconds } = timed(() => fitIsolationForest(ex, X, 1, { nEstimators: 2, contamination: 0.01 }));
    expect(result.offset).toBeCloseTo(percentile(result.scores, 0.01), 12);
    expect(seconds).toBeLessThan(SECONDS);
  });
});
