/**
 * Harness for the annex computations (Proving scientific accuracy §1, §3): one suite per component
 * (tests/accuracy/<engine>/annex/<component>.test.ts), one reference script per component
 * (reference/annex/<component>.py, payload {"item", "cases": [input…]} → {"results": [[values…]…]}).
 * Each item gets its corpus / grid cases, its edge cases and, for closed-form items, a fuzzing batch;
 * every comparison is recorded under the item's annex id ("<component>.<name>").
 */
import { beforeAll, describe, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { seeded } from "./datasets";
import { runReference } from "./python";
import { expectParity, type Values } from "./record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let engineExports: EngineExports | null = null;
export async function annexEngine(): Promise<EngineExports> {
  if (engineExports) return engineExports;
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  return (engineExports = s.exports);
}

export interface AnnexCase {
  name: string;
  /** Sent to the reference script. */
  input: unknown;
  /** SpinoML's values for this case. */
  spino: (ex: EngineExports) => Values | Promise<Values>;
  corpus?: string;
  tol?: number;
  /**
   * The reference returns test statistics (SpinoML's side: zeros) whose absolute values must stay within tol, the
   * critical value. Compared and recorded absolutely: the relative rule (÷ max(1, |reference|)) would cap a large
   * statistic at 1 and let it pass.
   */
  statistic?: boolean;
}

export interface AnnexItemSpec {
  cases: () => AnnexCase[];
  edge: () => AnnexCase[];
  fuzz?: { seed: number; count: number; make: (r: () => number, i: number) => AnnexCase };
  tol?: number;
}

/** area "chart": each item is a chart kind (recorded under area chart, id = the kind). */
export function annexSuite(spec: { url: string; component: string; script: string; tol?: number; timeout?: number; area?: "annex" | "chart"; items: Record<string, AnnexItemSpec> }): void {
  const area = spec.area ?? "annex";
  describe(`${area} ${spec.component}`, () => {
    let ex: EngineExports;
    beforeAll(async () => {
      ex = await annexEngine();
    });
    for (const [item, s] of Object.entries(spec.items)) {
      const id = area === "chart" ? item : `${spec.component}.${item}`;
      const tol = s.tol ?? spec.tol ?? 1e-12;
      const run = async (cases: AnnexCase[], kind: "parity" | "edge" | "fuzz", fuzzName?: string) => {
        const got: Values[] = [];
        for (const c of cases) got.push(await c.spino(ex));
        // ±∞ and NaN do not survive JSON: sent as "inf" / "-inf" / "nan" strings.
        const enc = (v: unknown): unknown => (typeof v === "number" && !Number.isFinite(v) ? (Number.isNaN(v) ? "nan" : v > 0 ? "inf" : "-inf") : Array.isArray(v) ? v.map(enc) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, enc(x)])) : v);
        const raw = runReference<{ results: Values[] }>(spec.script, { item, cases: cases.map((c) => enc(c.input)) });
        // ±∞ / NaN come back as strings too: decoded before the comparison.
        const dec = (v: unknown): unknown => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : v === "nan" ? NaN : Array.isArray(v) ? v.map(dec) : v);
        const ref = { results: raw.results.map((r) => dec(r) as Values) };
        const failures: string[] = [];
        const one = (c: Parameters<typeof expectParity>[1]) => {
          try {
            expectParity(spec.url, c);
          } catch (e) {
            failures.push(e instanceof Error ? e.message.split("\n")[0]! : String(e));
          }
        };
        if (kind === "fuzz") {
          const flat = (v: Values[]) => v.flatMap((x) => (x !== null && typeof x === "object" && "length" in x ? Array.from(x as ArrayLike<number>) : [x as number]));
          one({ area, id, kind, case: fuzzName!, actual: flat(got), expected: flat(ref.results), tol });
        } else cases.forEach((c, i) => one({ area, id, kind, case: c.name, ...(c.corpus ? { corpus: c.corpus } : {}), ...(c.statistic ? { actual: ref.results[i]!, expected: got[i]! } : { actual: got[i]!, expected: ref.results[i]! }), tol: c.tol ?? tol }));
        if (failures.length) throw new Error(`${failures.length} comparison(s) failed:\n${failures.join("\n")}`);
      };
      it(`${item}: cases`, () => run(s.cases(), "parity"), spec.timeout ?? 600_000);
      it(`${item}: edge cases`, () => run(s.edge(), "edge"), spec.timeout ?? 600_000);
      if (s.fuzz) {
        const fz = s.fuzz;
        it(`${item}: differential fuzzing (${fz.count} inputs)`, () => {
          const r = seeded(fz.seed);
          return run(Array.from({ length: fz.count }, (_, i) => fz.make(r, i)), "fuzz", `fuzz seed ${fz.seed} (${fz.count} inputs)`);
        }, spec.timeout ?? 600_000);
      }
    }
  });
}

/** A grid of n points from a to b (inclusive). */
export const grid = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
