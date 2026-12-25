/**
 * Shared harness for the preprocessing-operation accuracy suites (Proving scientific accuracy §3.5).
 * A suite declares its cases; the harness runs SpinoML's script (optionally after a 70 / 30 split,
 * so fitted steps learn from the training rows only), calls the Python reference
 * (reference/preprocessing/ops.py) once per batch, and compares whole tables: column names, row
 * order (as input row positions; −1 for new rows) and every value.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { createDataset } from "../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../src/dataset/types";
import { makeStep, newScript, runPipeline } from "../../../src/pipeline";
import type { RoleMap } from "../../../src/workspace/roles";
import { loadCorpus } from "../corpus";
import { seeded } from "../datasets";
import { runReference } from "../python";
import { expectParity } from "../record";

export type Cell = number | string | null;
export type Data = Record<string, Cell[]>;
export interface Table { names: string[]; rows: number[]; cols: Record<string, Cell[]> }
export type Params = Record<string, unknown>;

export interface OpCase {
  name: string;
  /** A corpus file (read by both sides) … */
  corpus?: string;
  /** … restricted to these columns (default: all), or inline data (fuzzing, small edge cases). */
  load?: string[];
  data?: Data;
  /** Text columns of inline data that must be Text rather than Categorical. */
  columns: string[];
  params: Params;
  roles?: Record<string, string>;
  /** Other datasets by id (combine operations), inline. */
  others?: Record<string, Data>;
  /** Run a 70 / 30 split first (seed 5): fitted steps learn from the training rows. */
  split?: boolean;
  /** Compare only these output columns (default: all). */
  only?: string[];
  /** Store these inline columns with another type: Integer / Boolean (0/1 cells), Text, Date (ISO dates), Datetime (ISO, optional offset; none = naive). */
  types?: Record<string, "Integer" | "Boolean" | "Text" | "Date" | "Datetime">;
  /** Compare only the output rows that came from test rows (operations whose training rows are random, e.g. out-of-fold). */
  testRowsOnly?: boolean;
  /** Extra input for the reference only (e.g. a formula written in Python). */
  ref?: unknown;
  /** Tolerance for this case (default: the suite's). */
  tol?: number;
  /** Do not compare input-row positions (operations that build new rows: group by, pivot, melt). */
  noRows?: boolean;
  /** SpinoML must refuse this input with a message matching this pattern (the reference raises too, or the value has no meaning); nothing is compared. */
  refuse?: RegExp;
}

function datetimeValue(s: string): { epochMs: number; offsetMinutes: number | null; naive: boolean } {
  const m = /(Z|[+-]\d{2}:\d{2})$/.exec(s);
  if (!m) return { epochMs: Date.parse(s + "Z"), offsetMinutes: null, naive: true };
  const off = m[1] === "Z" ? 0 : (m[1]![0] === "-" ? -1 : 1) * (Number(m[1]!.slice(1, 3)) * 60 + Number(m[1]!.slice(4, 6)));
  return { epochMs: Date.parse(s), offsetMinutes: off, naive: false };
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
let ex: EngineExports;
export async function engine(): Promise<EngineExports> {
  if (ex) return ex;
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  return (ex = s.exports);
}

/** Inline data as a dataset: numeric columns → Float, text → Categorical (null → missing). */
export async function datasetOf(id: string, data: Data, types: OpCase["types"] = {}): Promise<CanonicalDataset> {
  const names = Object.keys(data);
  const n = names.length ? (data[names[0]!] ?? []).length : 0;
  const cols: ColumnData[] = names.map((c) => {
    const v = data[c]!;
    const meta = (storedType: string) => ({ id: c, name: c, storedType, identifierLike: false }) as ColumnData["meta"];
    const valid = v.map((x) => x !== null);
    switch (types[c]) {
      case "Integer": return { meta: meta("Integer"), values: v.map((x) => BigInt(Math.round((x as number | null) ?? 0))), valid };
      case "Boolean": return { meta: meta("Boolean"), values: v.map((x) => x === 1 || x === "true"), valid };
      case "Text": return { meta: meta("Text"), values: v.map((x) => (x === null ? "" : String(x))), valid };
      case "Date": return { meta: meta("Date"), values: v.map((x) => (x === null ? "1970-01-01" : String(x))), valid };
      case "Datetime": return { meta: meta("Datetime"), values: v.map((x) => (x === null ? { epochMs: 0, offsetMinutes: null, naive: true } : datetimeValue(String(x)))), valid } as ColumnData;
    }
    if (v.every((x) => x === null || typeof x === "number")) return { meta: { id: c, name: c, storedType: "Float", identifierLike: false }, values: v.map((x) => (x as number | null) ?? 0), valid: v.map((x) => x !== null) };
    return { meta: { id: c, name: c, storedType: "Categorical", identifierLike: false, categories: [...new Set(v.filter((x): x is string => typeof x === "string"))] }, values: v.map((x) => (x === null ? "" : String(x))), valid: v.map((x) => x !== null) };
  });
  return createDataset({ id, rowCount: n, columns: cols });
}

/** A corpus file as inline data, typed as the importer would (numeric when every value parses). */
export function corpusData(name: string, load?: string[]): Data {
  const t = loadCorpus(name);
  const out: Data = {};
  for (const c of load ?? t.header) {
    const txt = t.text(c);
    const num = t.numeric(c);
    out[c] = txt.every((s, i) => s === "" || Number.isFinite(num[i]!) || s === "inf" || s === "-inf") ? num : txt.map((s) => (s === "" ? null : s));
  }
  return out;
}

const cell = (v: unknown, ok: boolean): Cell => (!ok ? null : typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : typeof v === "number" || typeof v === "string" ? v : v && typeof v === "object" && "epochMs" in v ? (v as { epochMs: number }).epochMs : String(v));

export async function runSpino(c: OpCase, op: string): Promise<{ table: Table; train: number[] | null }> {
  const e = await engine();
  const data = c.corpus ? corpusData(c.corpus, c.load) : c.data!;
  const ds = await datasetOf(c.corpus ?? "inline", data, c.types);
  const datasets = new Map<string, CanonicalDataset>();
  for (const [id, d] of Object.entries(c.others ?? {})) datasets.set(id, await datasetOf(id, d));
  const s = newScript("accuracy");
  if (c.split) s.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
  s.steps.push(makeStep(op, c.columns, c.params as never));
  const roles = { ...Object.fromEntries(Object.keys(data).map((k) => [k, "feature"])), ...(c.roles ?? {}) } as RoleMap;
  const res = await runPipeline(e, ds, roles, s, { datasets });
  const pos = new Map(ds.rowIds.map((id, i) => [id, i]));
  const out = res.output;
  const table: Table = { names: out.columns.map((x) => x.meta.name), rows: out.rowIds.map((id) => pos.get(id) ?? -1), cols: {} };
  for (const col of out.columns) table.cols[col.meta.name] = (col.values as unknown[]).map((v, i) => cell(v, col.valid[i]!));
  // Training rows as the split made them (before the operation, which may remove some of them).
  let train: number[] | null = null;
  if (c.split) {
    const only = newScript("accuracy");
    only.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
    const parts = await runPipeline(e, ds, roles, only, { datasets });
    const trainIds = new Set(parts.partitions?.rowIds.train ?? []);
    train = ds.rowIds.flatMap((id, i) => (trainIds.has(id) ? [i] : []));
  }
  return { table, train };
}

function flatten(t: Table, only?: string[], noRows?: boolean): Cell[] {
  const names = only ?? t.names;
  return [...(noRows ? [t.rows.length] : t.rows), ...names.flatMap((n) => t.cols[n] ?? [])];
}

/** Declare the suite of one operation: corpus cases, edge cases and a fuzzing batch. */
export function opSuite(spec: {
  op: string;
  reference: string;
  tol?: number;
  /** Reference script under tests/accuracy/reference/ (default preprocessing/ops.py). */
  script?: string;
  /** Compare a summary of SpinoML's output (sizes, class counts…) instead of the table, for random operations; the reference returns the summary as a table. Throw to fail an invariant. */
  summarize?: (t: Table, c: OpCase, input: Data, train: number[] | null) => Table;
  corpus: OpCase[];
  edge: OpCase[];
  fuzz?: { seed: number; count: number; make: (r: () => number, k: number) => OpCase | null };
}): void {
  const tol = spec.tol ?? 1e-12;
  const url = new URL(`./${spec.op}.test.ts`, import.meta.url).href;
  const batch = async (all: OpCase[], kind: "parity" | "edge" | "fuzz", fuzzName?: string) => {
    for (const c of all.filter((x) => x.refuse)) {
      await expect(runSpino(c, spec.op), `${spec.op} — ${c.name}: must be refused`).rejects.toThrow(c.refuse!);
      expectParity(url, { area: "operation", id: spec.op, kind, case: c.name, actual: [1], expected: [1], tol });
    }
    const cases = all.filter((x) => !x.refuse);
    if (!cases.length) return;
    const got: Array<{ table: Table; train: number[] | null }> = [];
    for (const c of cases) got.push(await runSpino(c, spec.op));
    const ref = runReference<{ results: Array<Table | { error: string }> }>(spec.script ?? "preprocessing/ops.py", {
      cases: cases.map((c, i) => ({ op: spec.op, corpus: c.corpus ?? null, load: c.load ?? null, data: c.corpus ? null : c.data, types: c.types ?? {}, ref: c.ref ?? null, columns: c.columns, params: c.params, roles: c.roles ?? {}, others: c.others ?? {}, train: got[i]!.train })),
    });
    if (spec.summarize) got.forEach((g, i) => (g.table = spec.summarize!(g.table, cases[i]!, cases[i]!.data ?? corpusData(cases[i]!.corpus!, cases[i]!.load), g.train)));
    const testOnly = (t: Table, c: OpCase, train: number[] | null): Table => {
      if (!c.testRowsOnly || !train) return t;
      const tr = new Set(train);
      const keep = t.rows.map((r, k) => (tr.has(r) ? -1 : k)).filter((k) => k >= 0);
      return { names: t.names, rows: keep.map((k) => t.rows[k]!), cols: Object.fromEntries(Object.entries(t.cols).map(([n, v]) => [n, keep.map((k) => v[k]!)])) };
    };
    const pairs = cases.map((c, i) => {
      const r = ref.results[i]!;
      if ("error" in r) throw new Error(`reference failed on ${c.name}: ${r.error}`);
      expect(got[i]!.table.names, `${spec.op} — ${c.name}: output columns`).toEqual(c.only ? expect.arrayContaining(c.only) : r.names);
      return { c, actual: flatten(testOnly(got[i]!.table, c, got[i]!.train), c.only, c.noRows), expected: flatten(testOnly(r, c, got[i]!.train), c.only, c.noRows) };
    });
    if (kind === "fuzz") expectParity(url, { area: "operation", id: spec.op, kind, case: fuzzName!, actual: pairs.flatMap((p) => p.actual), expected: pairs.flatMap((p) => p.expected), tol });
    else for (const p of pairs) expectParity(url, { area: "operation", id: spec.op, kind, case: p.c.name, ...(p.c.corpus ? { corpus: p.c.corpus } : {}), actual: p.actual, expected: p.expected, tol: p.c.tol ?? tol });
  };
  describe(`${spec.op} vs ${spec.reference}`, () => {
    beforeAll(async () => void (await engine()));
    it("corpus cases", async () => batch(spec.corpus, "parity"));
    it("edge cases", async () => batch(spec.edge, "edge"));
    if (spec.fuzz) {
      const fz = spec.fuzz;
      it(`differential fuzzing (${fz.count} inputs)`, async () => {
        const r = seeded(fz.seed);
        const cases: OpCase[] = [];
        for (let k = 0; k < fz.count; k++) {
          const c = fz.make(r, k);
          if (c) cases.push(c);
        }
        await batch(cases, "fuzz", `fuzz seed ${fz.seed} (${cases.length} inputs)`);
      });
    }
  });
}

/** Random inline data for fuzzing: numeric columns with missing values, text columns. */
export function randomNumbers(r: () => number, n: number, opts: { missing?: number; scale?: number; integers?: boolean } = {}): Cell[] {
  const scale = opts.scale ?? 10 ** (r() * 6 - 3);
  return Array.from({ length: n }, () => (r() < (opts.missing ?? 0.1) ? null : opts.integers ? Math.round((r() - 0.5) * 20) : (r() - 0.5) * scale));
}
const ALPHABET = ["a", "b", "Z", " ", "-", ",", "1", "7", "é", "ß", "東", "\t", ".", "_"];
export function randomTexts(r: () => number, n: number, opts: { missing?: number; maxLen?: number } = {}): Cell[] {
  const out: Cell[] = Array.from({ length: n }, () => (r() < (opts.missing ?? 0.1) ? null : Array.from({ length: 1 + Math.floor(r() * (opts.maxLen ?? 8)) }, () => ALPHABET[Math.floor(r() * ALPHABET.length)]).join("")));
  // At least one text value, so the column is typed as text (an all-missing column would be numeric).
  if (!out.some((v) => v !== null)) out[0] = "a";
  return out;
}

/**
 * Model-based feature selection (rfe, rfecv, sequential_select, select_from_model) with the models that
 * have no deterministic scikit-learn counterpart (random draws, or no coefficients): properties only —
 * models without coefficients or importances are refused where the selection ranks by them (opts.importances);
 * the selection runs, keeps between 1 and `max` features of the inputs (exactly `max` when `exact`), and
 * gives the same selection twice.
 */
export function selectionProperties(op: string, params: (algorithm: string) => Params, opts: { max: number; exact: boolean; importances?: boolean }): void {
  const REG = ["svr", "knn_regressor", "decision_tree_regressor", "random_forest_regressor", "gradient_boosting_regressor", "mlp"];
  const CLS = ["svc", "knn_classifier", "gaussian_nb", "decision_tree_classifier", "random_forest_classifier", "gradient_boosting_classifier", "mlp"];
  const features = ["x1", "x2", "x3", "x4"];
  const NO_IMPORTANCES = ["svr", "svc", "knn_regressor", "knn_classifier", "gaussian_nb", "mlp"];
  const reg = corpusData("reg_small");
  const bin = corpusData("bin_small");
  const cls: Data = { ...bin, y: bin.y!.map((v) => (v === 1 ? "yes" : "no")) };
  describe(`${op} with the other models (properties: no deterministic reference)`, () => {
    beforeAll(async () => void (await engine()));
    for (const [task, algorithm] of [...REG.map((a) => ["regression", a] as const), ...CLS.map((a) => ["classification", a] as const)]) {
      it(`${algorithm} (${task})`, async () => {
        const c: OpCase = { name: algorithm, data: task === "regression" ? reg : cls, columns: features, params: params(algorithm), roles: { y: "target" } };
        // Selections ranked by the model's coefficients or importances refuse the models that have neither (as scikit-learn).
        if (opts.importances && NO_IMPORTANCES.includes(algorithm)) {
          await expect(runSpino(c, op), `${op} with ${algorithm}`).rejects.toThrow(/neither coefficients nor feature importances/);
          return;
        }
        const a = await runSpino(c, op);
        const b = await runSpino(c, op);
        const kept = a.table.names.filter((n) => features.includes(n));
        expect(kept.length, `${op} with ${algorithm}: features kept`).toBeGreaterThanOrEqual(1);
        if (opts.exact) expect(kept.length).toBe(opts.max);
        else expect(kept.length).toBeLessThanOrEqual(opts.max);
        expect(b.table.names, `${op} with ${algorithm}: the same selection twice`).toEqual(a.table.names);
        expect(a.table.names).toContain("y");
      }, 300_000);
    }
  });
}
