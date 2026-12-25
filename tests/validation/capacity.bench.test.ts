/**
 * Capacity benchmark (engines plan 9.2, P-G10): every algorithm and operation on growing synthetic
 * data, time and Wasm memory per size, until a size fails or exceeds the time budget. Writes
 * validation/capacity.json and src/validation/capacity-data.ts. Runs only with SPINOML_CAPACITY=1.
 * Measured in Node (the same V8 / Wasm engine as Chrome); a browser tab has less memory.
 * Env: SPINOML_CAPACITY_SIZES (default 1000,4000,16000,64000), SPINOML_CAPACITY_BUDGET_MS (default 15000),
 * SPINOML_CAPACITY_ONLY (comma-separated ids).
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "../../src/models/specs";
import "../../src/pipeline/ops";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { listAlgorithms } from "../../src/models/registry";
import { listOperations } from "../../src/pipeline/registry";
import { runPipeline } from "../../src/pipeline/executor";
import { SCRIPT_SCHEMA_VERSION, type Pipeline } from "../../src/pipeline/spec";
import { runExperiment, type ExperimentConfig } from "../../src/evaluation/protocol";
import type { RoleMap } from "../../src/workspace/roles";
import { olsLine } from "../../src/engine/chart-stats-api";
import type { CapacityData, CapacityEntry } from "../../src/validation/cost";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const P = 8;
const SIZES = (process.env.SPINOML_CAPACITY_SIZES ?? "1000,4000,16000,64000").split(",").map(Number);
const BUDGET = Number(process.env.SPINOML_CAPACITY_BUDGET_MS ?? 15000);
const ONLY = process.env.SPINOML_CAPACITY_ONLY ? new Set(process.env.SPINOML_CAPACITY_ONLY.split(",")) : null;

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
async function synthetic(n: number): Promise<CanonicalDataset> {
  const r = rng(n);
  const g = () => r() + r() + r() + r() - 2;
  const cols: number[][] = Array.from({ length: P }, () => Array.from({ length: n }, g));
  const yr = cols[0]!.map((v, i) => 2 * v - cols[1]![i]! + g());
  const yc = yr.map((v) => (v < -1 ? "low" : v < 1 ? "mid" : "high"));
  const cat = yr.map((_, i) => ["a", "b", "c", "d"][i % 4]!);
  const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
  const s = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)].sort() }, values: v, valid: v.map(() => true) });
  return createDataset({ id: `bench-${n}`, rowCount: n, columns: [...cols.map((c, j) => f(`x${j}`, c)), f("yr", yr), s("yc", yc), s("cat", cat)] });
}
const wasm = fs.readFileSync(path.join(root, "build/spinoml-engine.wasm"));
async function engine(): Promise<EngineExports> {
  const s = await instantiateEngine(wasm);
  if (!s.ok) throw new Error(s.causes.join("; "));
  return s.exports;
}
function fitOf(points: CapacityEntry["points"], ex: EngineExports): CapacityEntry["fit"] {
  if (points.length < 2) return null;
  const ln = (v: number) => Math.log(Math.max(v, 1e-3));
  const t = olsLine(ex, points.map((q) => ln(q.rows)), points.map((q) => ln(q.ms)));
  const m = olsLine(ex, points.map((q) => ln(q.rows)), points.map((q) => ln(q.engineBytes)));
  return { timeLogA: t.intercept, timeExponent: t.slope, memLogA: m.intercept, memExponent: m.slope };
}

describe.skipIf(!process.env.SPINOML_CAPACITY)("capacity benchmark", () => {
  it("measures every algorithm and operation", async () => {
    const file = path.join(root, "validation/capacity.json");
    // With SPINOML_CAPACITY_ONLY the measured ids are merged into the existing table.
    const previous: CapacityData | null = ONLY && fs.existsSync(file) ? (JSON.parse(fs.readFileSync(file, "utf8")) as CapacityData) : null;
    const data: CapacityData = { generatedAt: new Date().toISOString(), environment: `Node ${process.version}, ${os.cpus()[0]?.model ?? "cpu"}, ${os.platform()}`, benchFeatures: P, algorithm: { ...(previous?.algorithm ?? {}) }, operation: { ...(previous?.operation ?? {}) } };
    const sets = new Map<number, CanonicalDataset>();
    const ds = async (n: number) => sets.get(n) ?? (sets.set(n, await synthetic(n)), sets.get(n)!);
    const helper = await engine();
    const feats = Object.fromEntries(Array.from({ length: P }, (_, j) => [`x${j}`, "feature"]));
    for (const spec of listAlgorithms({ includeBaselines: true })) {
      if (ONLY && !ONLY.has(spec.id)) continue;
      const roles = { ...feats, yr: spec.family === "regression" ? "target" : "exclude", yc: spec.family === "classification" ? "target" : "exclude", cat: "exclude" } as RoleMap;
      const protocol = (spec.needsTarget ? { kind: "holdout", test: 0.25, seed: 1 } : { kind: "none" }) as ExperimentConfig["protocol"];
      const entry: CapacityEntry = { label: spec.label, points: [], stoppedAt: null, fit: null };
      for (const n of SIZES) {
        const ex = await engine();
        const d = await ds(n);
        const t0 = performance.now();
        try {
          await runExperiment(ex, { dataset: d, roles }, { algorithmId: spec.id, protocol, baselines: false });
        } catch (e) {
          entry.stoppedAt = { rows: n, reason: (e instanceof Error ? e.message : String(e)).slice(0, 200) };
          break;
        }
        const ms = performance.now() - t0;
        entry.points.push({ rows: n, ms, engineBytes: ex.memory.buffer.byteLength });
        if (ms > BUDGET) {
          entry.stoppedAt = { rows: SIZES[SIZES.indexOf(n) + 1] ?? n * 4, reason: `over the ${BUDGET / 1000} s budget at ${n} rows` };
          break;
        }
      }
      entry.fit = fitOf(entry.points, helper);
      data.algorithm[spec.id] = entry;
      console.log(`algorithm ${spec.id}: ${entry.points.map((q) => `${q.rows}:${Math.round(q.ms)}ms`).join(" ")}${entry.stoppedAt ? ` | stopped: ${entry.stoppedAt.reason}` : ""}`);
    }
    for (const op of listOperations()) {
      if (ONLY && !ONLY.has(op.id)) continue;
      const entry: CapacityEntry = { label: op.label, points: [], stoppedAt: null, fit: null };
      const req = op.columns;
      const numeric = Array.from({ length: P }, (_, j) => `x${j}`);
      let explicit: string[] = [];
      if (req) {
        const types = req.types as readonly string[] | undefined;
        const pool = !types || types.includes("Float") ? numeric : types.includes("Categorical") || types.includes("String") ? ["cat"] : [];
        explicit = pool.slice(0, Math.max(req.min, Math.min(req.max ?? pool.length, pool.length)));
        if (explicit.length < req.min) {
          entry.stoppedAt = { rows: SIZES[0]!, reason: "needs columns the benchmark data does not have" };
          data.operation[op.id] = entry;
          continue;
        }
      }
      const pipeline: Pipeline = { kind: "spinoml-script", schemaVersion: SCRIPT_SCHEMA_VERSION, id: "bench", name: "bench", steps: [{ id: "s1", opId: op.id, opVersion: op.version, columns: { mode: "include", explicit, rules: [] }, params: {}, fitOn: "all", enabled: true, downloadAfter: false }] };
      for (const n of SIZES) {
        const ex = await engine();
        const d = await ds(n);
        const t0 = performance.now();
        try {
          await runPipeline(ex, d, { yr: "target" } as RoleMap, pipeline, { keepStepOutputs: false });
        } catch (e) {
          entry.stoppedAt = { rows: n, reason: (e instanceof Error ? e.message : String(e)).slice(0, 200) };
          break;
        }
        const ms = performance.now() - t0;
        entry.points.push({ rows: n, ms, engineBytes: ex.memory.buffer.byteLength });
        if (ms > BUDGET) {
          entry.stoppedAt = { rows: SIZES[SIZES.indexOf(n) + 1] ?? n * 4, reason: `over the ${BUDGET / 1000} s budget at ${n} rows` };
          break;
        }
      }
      entry.fit = fitOf(entry.points, helper);
      data.operation[op.id] = entry;
      console.log(`operation ${op.id}: ${entry.points.map((q) => `${q.rows}:${Math.round(q.ms)}ms`).join(" ")}${entry.stoppedAt ? ` | stopped: ${entry.stoppedAt.reason}` : ""}`);
    }
    fs.mkdirSync(path.join(root, "validation"), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(data, null, 2) + "\n");
    fs.writeFileSync(path.join(root, "src/validation/capacity-data.ts"), `/** Generated by tests/validation/capacity.bench.test.ts (SPINOML_CAPACITY=1). Do not edit. */\nimport type { CapacityData } from "./cost";\n\nexport const CAPACITY: CapacityData = ${JSON.stringify(data, null, 2)};\n`);
    expect(Object.keys(data.algorithm).length + Object.keys(data.operation).length).toBeGreaterThan(0);
  }, 6 * 3600 * 1000);
});
