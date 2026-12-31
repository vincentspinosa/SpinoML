/**
 * Script files: the steps, the output, and the names of the columns they refer to (so that a script can be
 * bound by name to another dataset).
 */
import { getOperation, hasOperation } from "../pipeline/registry";
import { serializeScript } from "../pipeline/serialize";
import type { Pipeline } from "../pipeline/spec";
import { DEFAULT_OUTPUT, withMode, type OutputConfig } from "./script-output";

/** The output of a script file. `stratifyBy` is a column NAME (portable); null = the target. */
export interface ScriptOutputBlock {
  mode: OutputConfig["mode"];
  percentages: number[];
  stratifyBy: string | null | false;
  seed: string;
  /** Written only when not the default "same": the datasets of the steps are given whole. */
  intermediate?: "full";
}

export interface ScriptFile extends Pipeline {
  /** The output block; absent: the whole output. */
  output?: ScriptOutputBlock;
  columnNames?: Record<string, string>;
}

/** The output as written in a script file. */
export function outputBlock(c: OutputConfig, nameOf: (id: string) => string | undefined): ScriptOutputBlock {
  return { mode: c.mode, percentages: [...c.parts], stratifyBy: c.stratify ? (c.stratifyColumn ? (nameOf(c.stratifyColumn) ?? null) : null) : false, seed: c.seed, ...(c.intermediate === "full" ? { intermediate: "full" as const } : {}) };
}

/** Read the output of a script file (none: the full dataset). */
export function outputFromFile(raw: ScriptFile, idOf: (name: string) => string | undefined): OutputConfig {
  const o = raw.output as Partial<ScriptOutputBlock> | undefined;
  const base: OutputConfig = { ...DEFAULT_OUTPUT };
  if (!o || typeof o !== "object") return base;
  const modes = ["full", "train_test", "train_val", "train_val_test"];
  const mode = modes.includes(o.mode as string) ? (o.mode as OutputConfig["mode"]) : "full";
  const parts = Array.isArray(o.percentages) ? o.percentages : null;
  const want = mode === "full" ? 1 : mode === "train_val_test" ? 3 : 2;
  const ok = parts && parts.length === want && parts.every((x) => Number.isFinite(x) && x > 0) && Math.round(parts.reduce((a, b) => a + b, 0)) === 100;
  const withM = withMode(base, mode);
  const stratify = "stratifyBy" in o && o.stratifyBy !== false;
  const stratifyColumn = typeof o.stratifyBy === "string" ? (idOf(o.stratifyBy) ?? null) : null;
  return { ...withM, ...(ok ? { parts: [...parts!] } : {}), stratify, stratifyColumn, seed: typeof o.seed === "string" && /^\d+$/.test(o.seed) ? o.seed : base.seed, ...(o.intermediate === "full" ? { intermediate: "full" as const } : {}) };
}

/** A script file: the script, its output, and the names of the columns its steps use. */
export function scriptFileFromParts(p: Pipeline, c: OutputConfig, names: Record<string, string>, nameOf: (id: string) => string | undefined): ScriptFile {
  return { ...(JSON.parse(serializeScript(p)) as Pipeline), output: outputBlock(c, nameOf), columnNames: names };
}

/** Column ids of a script made on another dataset → the ids of the same names here (unmatched ids stay and are reported by validation). */
export function rebindColumns(p: Pipeline, names: Record<string, string>, columns: Array<{ id: string; name: string }>, open = false): { script: Pipeline; unmatched: string[] } {
  const byName = new Map(columns.map((c) => [c.name, c.id]));
  const unmatched = new Set<string>();
  const map = (id: string): string => {
    if (columns.some((c) => c.id === id && (!names[id] || c.name === names[id]))) return id;
    const n = names[id];
    const to = n !== undefined ? byName.get(n) : undefined;
    // Not here yet: an earlier step makes it when it runs. The step keeps the name.
    if (to === undefined && open) return n ?? id;
    if (to === undefined) {
      unmatched.add(n ?? id);
      return id;
    }
    return to;
  };
  const steps = p.steps.map((st) => {
    const params = { ...st.params };
    if (hasOperation(st.opId)) {
      for (const spec of getOperation(st.opId).params) {
        const v = params[spec.name];
        if (spec.type === "column" && typeof v === "string") params[spec.name] = map(v);
        if (spec.type === "columns" && Array.isArray(v)) params[spec.name] = v.map((x) => (typeof x === "string" ? map(x) : x));
      }
    }
    return { ...st, columns: { ...st.columns, explicit: st.columns.explicit.map(map) }, params };
  });
  return { script: { ...p, steps }, unmatched: [...unmatched] };
}

