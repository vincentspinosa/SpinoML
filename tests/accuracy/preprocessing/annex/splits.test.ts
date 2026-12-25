/** Split properties on SpinoML's partitions: sizes, stratification, disjointness, groups, temporal order, seeds, and fitted steps learning from the training part only (Proving scientific accuracy §3.5.3). */
import { makeStep, newScript, runPipeline } from "../../../../src/pipeline";
import type { RoleMap } from "../../../../src/workspace/roles";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { corpusData, datasetOf, engine, type Data } from "../ops.shared";

type Parts = { train: number[]; validation: number[]; test: number[] };
async function partitions(data: Data, op: string, params: Record<string, unknown>, roles: Record<string, string> = {}, after: Array<[string, string[], Record<string, unknown>]> = []): Promise<{ parts: Parts; n: number; out: Record<string, Array<number | null>> }> {
  const ds = await datasetOf("inline", data);
  const s = newScript("accuracy");
  s.steps.push(makeStep(op, [], params as never));
  for (const [o, cols, p] of after) s.steps.push(makeStep(o, cols, p as never));
  const r = { ...Object.fromEntries(Object.keys(data).map((k) => [k, "feature"])), ...roles } as RoleMap;
  const res = await runPipeline(await engine(), ds, r, s);
  const pos = new Map(ds.rowIds.map((id, i) => [id, i]));
  const ids = (res.partitions?.rowIds ?? {}) as Record<string, string[]>;
  const get = (k: string) => (ids[k] ?? []).map((id) => pos.get(id)!);
  const out: Record<string, Array<number | null>> = {};
  const rowOf = res.output.rowIds.map((id) => pos.get(id)!);
  for (const col of res.output.columns) { const v: Array<number | null> = Array(ds.rowIds.length).fill(null); (col.values as number[]).forEach((x, i) => (v[rowOf[i]!] = col.valid[i] ? x : null)); out[col.meta.name] = v; }
  return { parts: { train: get("train"), validation: get("validation"), test: get("test") }, n: ds.rowIds.length, out };
}

const CORP = ["reg_small", "reg_medium", "diabetes", "bin_medium", "iris", "wine", "breast_cancer", "multi_medium", "edge_imbalance", "clusters"];
const target = (c: string) => (c === "clusters" ? "cluster" : ["iris", "wine", "breast_cancer", "diabetes"].includes(c) ? "target" : "y");
const pcase = (name: string, item: string, data: Data, op: string, params: Record<string, unknown>, extra: (p: Awaited<ReturnType<typeof partitions>>) => Record<string, unknown>, spinoValue: (p: Awaited<ReturnType<typeof partitions>>) => number[] | Array<number | null> | Promise<number[] | Array<number | null>>, roles?: Record<string, string>, after?: Array<[string, string[], Record<string, unknown>]>, corpus?: string): AnnexCase => {
  let part: Awaited<ReturnType<typeof partitions>> | null = null;
  return {
    name, ...(corpus ? { corpus } : {}),
    // Read after spino: extra() may use values that spinoValue computes (the seed item).
    get input() { return part ? { parts: part.parts, n: part.n, ...extra(part) } : {}; },
    spino: async () => { const p = await partitions(data, op, params, roles, after); part = p; return spinoValue(p); },
  } as AnnexCase;
};
const sizesOf = (p: Parts, three: boolean) => (three ? [p.train.length, p.validation.length, p.test.length] : [p.train.length, p.test.length]);
const tt = (test: number) => ({ test, shuffle: true, seed: 3, stratify: "none" });
const tvt = (val: number, test: number) => ({ validation: val, test, shuffle: true, seed: 3, stratify: "none" });

annexSuite({
  url: import.meta.url,
  component: "splits",
  script: "annex/splits_props.py",
  tol: 0,
  items: {
    sizes: {
      cases: () => CORP.map((c, i) => { const three = i % 2 === 1; const props = three ? [1 - 0.15 - 0.2 - (i % 3) * 0.01, 0.15, 0.2 + (i % 3) * 0.01] : [1 - (0.1 + 0.05 * (i % 5)), 0.1 + 0.05 * (i % 5)]; return pcase(`${c}: ${props.map((x) => x.toFixed(2)).join(" / ")}`, "sizes", corpusData(c), three ? "split_train_val_test" : "split_train_test", three ? tvt(props[1]!, props[2]!) : tt(props[1]!), () => ({ props }), (p) => sizesOf(p.parts, three), undefined, undefined, c); }),
      edge: () => [pcase("7 rows, 0.15 / 0.15", "sizes", { a: [1, 2, 3, 4, 5, 6, 7] }, "split_train_val_test", tvt(0.15, 0.15), () => ({ props: [0.7, 0.15, 0.15] }), (p) => sizesOf(p.parts, true))],
    },
    stratification: {
      // Classification targets (a numeric target is stratified on quantile bins).
      cases: () => ["bin_small", "bin_medium", "multi_small", "multi_medium", "iris", "wine", "breast_cancer", "edge_imbalance", "clusters", "edge_ties"].map((c, i) => { const three = i % 2 === 1; const props = three ? [0.6, 0.2, 0.2] : [0.75, 0.25]; return pcase(`${c}, stratified on the target${three ? ", 60 / 20 / 20" : ""}`, "stratification", corpusData(c), three ? "split_train_val_test" : "split_train_test", { ...(three ? tvt(0.2, 0.2) : tt(0.25)), stratify: "target", stratifyBins: 4 }, () => ({ props, y: corpusData(c)[target(c)]!.map(String) }), () => [1, 1, 1], { [target(c)]: "target" }, undefined, c); }),
      edge: () => [pcase("small classes (3 rows for 3 partitions)", "stratification", { a: Array.from({ length: 24 }, (_, i) => i), y: [...Array(18).fill("u"), "v", "v", "v", "w", "w", "w"] }, "split_train_val_test", { ...tvt(0.2, 0.2), stratify: "target" }, (p) => ({ props: [0.6, 0.2, 0.2], y: [...Array(18).fill("u"), "v", "v", "v", "w", "w", "w"], _: p.n }), () => [1, 1, 1], { y: "target" })],
    },
    disjoint: {
      cases: () => CORP.map((c, i) => pcase(`${c}, ${i % 2 ? "three parts" : "two parts"}`, "disjoint", corpusData(c), i % 2 ? "split_train_val_test" : "split_train_test", i % 2 ? tvt(0.2, 0.1) : tt(0.3), () => ({}), (p) => [0, p.n, p.n], undefined, undefined, c)),
      edge: () => [pcase("2 rows", "disjoint", { a: [1, 2] }, "split_train_test", tt(0.5), () => ({}), (p) => [0, p.n, p.n])],
    },
    groups: {
      cases: () => CORP.map((c, i) => { const d = corpusData(c); const n = d[target(c)]!.length; const g = Array.from({ length: n }, (_, r) => `g${(r * 7 + i) % (5 + i * 3)}`); return pcase(`${c}: ${5 + i * 3} groups`, "groups", { ...d, grp: g }, "split_group", { test: 0.3, groupColumn: "grp", seed: 4 + i }, () => ({ groups: g }), () => [0, 0, 0], undefined, undefined, c); }),
      edge: () => [pcase("two groups", "groups", { a: [1, 2, 3, 4], grp: ["x", "x", "y", "y"] }, "split_group", { test: 0.5, groupColumn: "grp", seed: 1 }, () => ({ groups: ["x", "x", "y", "y"] }), () => [0, 0, 0])],
    },
    temporal: {
      cases: () => CORP.map((c, i) => { const d = corpusData(c); const n = d[target(c)]!.length; const t = Array.from({ length: n }, (_, r) => r * 2 + (r % 3 === 0 ? 1 : 0)); return pcase(`${c}`, "temporal", { ...d, when: t }, "split_temporal", { timeColumn: "when", validation: i % 2 ? 0.15 : 0, test: 0.2 }, () => ({ time: t }), () => [1], undefined, undefined, c); }),
      edge: () => [pcase("equal times", "temporal", { a: [1, 2, 3, 4, 5], when: [1, 1, 1, 1, 1] }, "split_temporal", { timeColumn: "when", validation: 0, test: 0.4 }, () => ({ time: [1, 1, 1, 1, 1] }), () => [1])],
    },
    seed: {
      cases: () => CORP.map((c, i) => {
        const d = corpusData(c);
        let differs = 0;
        return pcase(`${c}, seed ${i}`, "seed", d, "split_train_test", { ...tt(0.3), seed: i }, (p) => ({ differs }), async (p) => {
          const again = await partitions(d, "split_train_test", { ...tt(0.3), seed: i });
          const other = await partitions(d, "split_train_test", { ...tt(0.3), seed: i + 1000 });
          const same = JSON.stringify(again.parts) === JSON.stringify(p.parts) ? 1 : 0;
          differs = JSON.stringify(other.parts) !== JSON.stringify(p.parts) ? 1 : 0;
          return [same, differs];
        }, undefined, undefined, c);
      }),
      edge: () => [pcase("3 rows", "seed", { a: [1, 2, 3] }, "split_train_test", tt(0.34), () => ({ differs: 0 }), () => [1, 0])],
    },
    no_leakage: {
      tol: 1e-12,
      cases: () => CORP.map((c, i) => { const d = corpusData(c); const cols = Object.keys(d).filter((k) => k !== target(c) && typeof d[k]![0] === "number").slice(0, 3); const op = i % 2 ? "impute_simple" : "scale_standard"; return pcase(`${c}: ${op} after the split`, "no_leakage", d, "split_train_test", { ...tt(0.3), seed: 9 + i }, (p) => ({ op, cols: cols.map((k) => d[k]) }), (p) => cols.flatMap((k) => p.out[k]!), undefined, [[op, cols, op === "impute_simple" ? { strategy: "mean" } : {}]], c); }),
      edge: () => [pcase("missing values in the training rows", "no_leakage", { a: [1, null, 3, 4, null, 6, 7, 8, 9, 10] }, "split_train_test", { ...tt(0.3), seed: 2 }, () => ({ op: "impute_simple", cols: [[1, null, 3, 4, null, 6, 7, 8, 9, 10]] }), (p) => p.out.a!, undefined, [["impute_simple", ["a"], { strategy: "mean" }]])],
    },
  },
});
