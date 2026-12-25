/**
 * Script files (MVP plan 2.4): the engine script, its download section, and the names of the
 * columns it refers to (so it can be bound by name to another dataset). Shared by the website and
 * the Node.js SDK (pure: no UI, no browser API).
 */
import { getOperation, hasOperation } from "../pipeline/registry";
import { serializeScript } from "../pipeline/serialize";
import type { Pipeline } from "../pipeline/spec";
import { DEFAULT_OUTPUT, withMode, type OutputConfig } from "./script-output";

/** Script file: the engine script, the download section, and the names of the columns it refers to. */
/** Download block of a script file (MVP plan 2.4). `stratifyBy` is a column NAME (portable); null = the target. */
export interface ScriptOutputBlock {
  mode: OutputConfig["mode"];
  percentages: number[];
  stratifyBy: string | null | false;
  seed: string;
  /** Written only when not the default "same": the steps' datasets downloaded whole. */
  intermediate?: "full";
}

export interface ScriptFile extends Pipeline {
  /** 2.1.0 block; 2.0.0 files may hold the former OutputConfig shape or nothing. */
  output?: ScriptOutputBlock | OutputConfig;
  columnNames?: Record<string, string>;
}

/** The download section as written in a script file. */
export function outputBlock(c: OutputConfig, nameOf: (id: string) => string | undefined): ScriptOutputBlock {
  return { mode: c.mode, percentages: [...c.parts], stratifyBy: c.stratify ? (c.stratifyColumn ? (nameOf(c.stratifyColumn) ?? null) : null) : false, seed: c.seed, ...(c.intermediate === "full" ? { intermediate: "full" as const } : {}) };
}

/** Read a script file's download block (2.1.0, the 2.0.0 shape, or none → full dataset). */
export function outputFromFile(raw: ScriptFile, idOf: (name: string) => string | undefined): OutputConfig {
  const o = raw.output as Partial<ScriptOutputBlock & OutputConfig> | undefined;
  const base: OutputConfig = { ...DEFAULT_OUTPUT };
  if (!o || typeof o !== "object") return base;
  const modes = ["full", "train_test", "train_val", "train_val_test"];
  const mode = modes.includes(o.mode as string) ? (o.mode as OutputConfig["mode"]) : "full";
  const parts = Array.isArray(o.percentages) ? o.percentages : Array.isArray(o.parts) ? o.parts : null;
  const want = mode === "full" ? 1 : mode === "train_val_test" ? 3 : 2;
  const ok = parts && parts.length === want && parts.every((x) => Number.isFinite(x) && x > 0) && Math.round(parts.reduce((a, b) => a + b, 0)) === 100;
  const withM = withMode(base, mode);
  const stratify = "stratifyBy" in o ? o.stratifyBy !== false : !!o.stratify;
  const stratifyColumn = "stratifyBy" in o ? (typeof o.stratifyBy === "string" ? (idOf(o.stratifyBy) ?? null) : null) : (o.stratifyColumn ?? null);
  return { ...withM, ...(ok ? { parts: [...parts!] } : {}), stratify, stratifyColumn, seed: typeof o.seed === "string" && /^\d+$/.test(o.seed) ? o.seed : base.seed, ...(o.intermediate === "full" ? { intermediate: "full" as const } : {}) };
}

export function columnRefs(p: Pipeline): string[] {
  const ids = new Set<string>();
  for (const st of p.steps) {
    for (const id of st.columns.explicit) ids.add(id);
    if (!hasOperation(st.opId)) continue;
    for (const spec of getOperation(st.opId).params) {
      const v = st.params[spec.name];
      if (spec.type === "column" && typeof v === "string") ids.add(v);
      if (spec.type === "columns" && Array.isArray(v)) for (const x of v) if (typeof x === "string") ids.add(x);
    }
  }
  return [...ids];
}

/** A script file: the script, its download block, and the names of the columns its steps use. */
export function scriptFileFromParts(p: Pipeline, c: OutputConfig, names: Record<string, string>, nameOf: (id: string) => string | undefined): ScriptFile {
  return { ...(JSON.parse(serializeScript(p)) as Pipeline), output: outputBlock(c, nameOf), columnNames: names };
}

/** Column ids of a script made on another dataset → the ids of the same names here (unmatched ids stay and are reported by validation). */
export function rebindColumns(p: Pipeline, names: Record<string, string>, columns: Array<{ id: string; name: string }>): { script: Pipeline; unmatched: string[] } {
  const byName = new Map(columns.map((c) => [c.name, c.id]));
  const unmatched = new Set<string>();
  const map = (id: string): string => {
    if (columns.some((c) => c.id === id && (!names[id] || c.name === names[id]))) return id;
    const n = names[id];
    const to = n !== undefined ? byName.get(n) : undefined;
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

