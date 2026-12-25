/**
 * Harness for the split operations (Proving scientific accuracy §3.5): a split creates partitions, not
 * values, so the comparison is on partition membership (unshuffled) or sizes (shuffled), against
 * reference/preprocessing/splits.py. Every case also checks that the partitions are disjoint and cover
 * every row.
 */
import { describe, expect, it } from "vitest";
import { makeStep, newScript, runPipeline } from "../../../../src/pipeline";
import type { RoleMap } from "../../../../src/workspace/roles";
import { seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";
import { corpusData, datasetOf, engine, type Data } from "../ops.shared";

export interface SplitCase { name: string; corpus?: string; data?: Data; params: Record<string, unknown>; roles?: Record<string, string>; time?: string; types?: Record<string, "Integer" | "Text">; compare: "membership" | "sizes" | "groups" | "groups+membership"; /** SpinoML must refuse this input with a message matching this pattern; nothing is compared. */ refuse?: RegExp }
type Parts = { train: number[]; validation: number[]; test: number[] };

async function runSplit(op: string, c: SplitCase): Promise<{ parts: Parts; n: number; time: number[] | null; groups: string[] | null }> {
  const data = c.data ?? corpusData(c.corpus!);
  const ds = await datasetOf(c.corpus ?? "inline", data, c.types);
  const s = newScript("accuracy");
  s.steps.push(makeStep(op, [], c.params as never));
  const roles = { ...Object.fromEntries(Object.keys(data).map((k) => [k, "feature"])), ...(c.roles ?? {}) } as RoleMap;
  const res = await runPipeline(await engine(), ds, roles, s);
  const pos = new Map(ds.rowIds.map((id, i) => [id, i]));
  const ids = (res.partitions?.rowIds ?? {}) as Record<string, string[]>;
  const get = (k: string) => (ids[k] ?? []).map((id) => pos.get(id)!);
  const gcol = c.params.groupColumn as string | undefined;
  return { parts: { train: get("train"), validation: get("validation"), test: get("test") }, n: ds.rowIds.length, time: c.time ? (data[c.time] as number[]) : null, groups: gcol ? data[gcol]!.map((v) => String(v)) : null };
}

export function splitSuite(spec: { op: string; reference: string; corpus: SplitCase[]; edge: SplitCase[]; fuzz: { seed: number; count: number; make: (r: () => number) => SplitCase } }): void {
  const url = new URL(`./${spec.op}.test.ts`, import.meta.url).href;
  const batch = async (all: SplitCase[], kind: "parity" | "edge" | "fuzz", fuzzName?: string) => {
    for (const c of all.filter((x) => x.refuse)) {
      await expect(runSplit(spec.op, c), `${spec.op} — ${c.name}: must be refused`).rejects.toThrow(c.refuse!);
      expectParity(url, { area: "operation", id: spec.op, kind, case: c.name, actual: [1], expected: [1], tol: 0 });
    }
    const cases = all.filter((x) => !x.refuse);
    if (!cases.length) return;
    const got: Array<Awaited<ReturnType<typeof runSplit>>> = [];
    for (const c of cases) got.push(await runSplit(spec.op, c));
    const ref = runReference<{ results: Array<Parts & { sizes: number[]; groupSizes?: number[] } | { error: string }> }>("preprocessing/splits.py", { cases: cases.map((c, i) => ({ op: spec.op, n: got[i]!.n, params: c.params, time: got[i]!.time, groups: got[i]!.groups })) });
    const pairs = cases.map((c, i) => {
      const r = ref.results[i]!;
      if ("error" in r) throw new Error(`reference failed on ${c.name}: ${r.error}`);
      const g = got[i]!.parts;
      const all = [...g.train, ...g.validation, ...g.test].sort((a, b) => a - b);
      expect(all, `${spec.op} — ${c.name}: partitions disjoint and covering every row`).toEqual(Array.from({ length: got[i]!.n }, (_, k) => k));
      const sizes = [g.train.length, g.validation.length, g.test.length];
      if (c.compare.startsWith("groups")) {
        const gr = got[i]!.groups!;
        const gTrain = new Set(g.train.map((k) => gr[k]!));
        const gTest = new Set(g.test.map((k) => gr[k]!));
        expect([...gTrain].filter((x) => gTest.has(x)), `${spec.op} — ${c.name}: no group on both sides`).toEqual([]);
        const member = c.compare === "groups+membership";
        return { c, actual: [gTrain.size, gTest.size, ...(member ? [...g.train, ...g.test] : [])], expected: [...r.groupSizes!, ...(member ? [...r.train, ...r.test] : [])] };
      }
      return c.compare === "membership"
        ? { c, actual: [...sizes, ...g.train, ...g.validation, ...g.test], expected: [...r.sizes, ...r.train, ...r.validation, ...r.test] }
        : { c, actual: sizes, expected: r.sizes };
    });
    if (kind === "fuzz") expectParity(url, { area: "operation", id: spec.op, kind, case: fuzzName!, actual: pairs.flatMap((p) => p.actual), expected: pairs.flatMap((p) => p.expected), tol: 0 });
    else for (const p of pairs) expectParity(url, { area: "operation", id: spec.op, kind, case: p.c.name, ...(p.c.corpus ? { corpus: p.c.corpus } : {}), actual: p.actual, expected: p.expected, tol: 0 });
  };
  describe(`${spec.op} vs ${spec.reference}`, () => {
    it("corpus cases", async () => batch(spec.corpus, "parity"), 120_000);
    it("edge cases", async () => batch(spec.edge, "edge"), 120_000);
    it(`differential fuzzing (${spec.fuzz.count} inputs)`, async () => {
      const r = seeded(spec.fuzz.seed);
      await batch(Array.from({ length: spec.fuzz.count }, () => spec.fuzz.make(r)), "fuzz", `fuzz seed ${spec.fuzz.seed} (${spec.fuzz.count} inputs)`);
    }, 120_000);
  });
}
