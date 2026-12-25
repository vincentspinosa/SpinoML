/**
 * Remembered import settings (audit 2.11): per file name, with the header (names and order) the
 * settings were made for. They are reapplied only to a file with the identical header; lossy
 * choices (values made missing, underflow stored as 0) are never reapplied silently: they come
 * back switched off and listed for re-confirmation with the new count of affected cells.
 * Kept in this session, and on this device when local storage is allowed.
 */
import { signal } from "@preact/signals";
import type { ColumnChoice, ImportDraftSettings, NumericChoices, TypeOverride } from "./run-import";

export interface RememberedImport {
  fileName: string;
  header: string[];
  draft: ImportDraftSettings;
  /** Without their lossy flag (see `lossy`). */
  overrides: Record<string, TypeOverride>;
  choices: Record<string, ColumnChoice>;
  /** Without lossy rules (see `lossy`). */
  numeric: NumericChoices;
  lossy: Array<{ column: string; kind: "convert" | "invalid" | "underflow" }>;
  savedAt: string;
}

const KEY = "spinoml.importSettings.v1";

function load(): Record<string, RememberedImport> {
  try {
    const raw = globalThis.localStorage?.getItem(KEY);
    return raw ? (JSON.parse(raw) as Record<string, RememberedImport>) : {};
  } catch {
    return {};
  }
}

export const rememberedImports = signal<Record<string, RememberedImport>>(load());

export function sameHeader(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

/** Split lossy choices out of the settings to remember. */
export function toRemembered(fileName: string, header: string[], draft: ImportDraftSettings, overrides: Record<string, TypeOverride>, choices: Record<string, ColumnChoice>, numeric: NumericChoices): RememberedImport {
  const lossy: RememberedImport["lossy"] = [];
  const ov: Record<string, TypeOverride> = {};
  for (const [c, o] of Object.entries(overrides)) {
    if (o.convertFailuresToMissing) lossy.push({ column: c, kind: "convert" });
    ov[c] = { ...o, convertFailuresToMissing: false };
  }
  const cols: NumericChoices["columns"] = {};
  for (const c of header) {
    const r = { ...numeric.global, ...numeric.columns[c] };
    if (r.invalid) lossy.push({ column: c, kind: "invalid" });
    if (r.underflow) lossy.push({ column: c, kind: "underflow" });
    const own = numeric.columns[c];
    if (own) {
      const { invalid: _i, underflow: _u, ...rest } = own;
      if (Object.keys(rest).length) cols[c] = rest;
    }
  }
  return {
    fileName,
    header: [...header],
    draft,
    overrides: ov,
    choices,
    numeric: { global: { ...numeric.global, invalid: false, underflow: false }, columns: cols },
    lossy,
    savedAt: new Date().toISOString(),
  };
}

export function remember(rec: RememberedImport): void {
  rememberedImports.value = { ...rememberedImports.value, [rec.fileName]: rec };
  try {
    globalThis.localStorage?.setItem(KEY, JSON.stringify(rememberedImports.value));
  } catch {
    /* storage full or blocked: the session copy still works */
  }
}

export function forgetRemembered(fileName?: string): void {
  if (fileName === undefined) rememberedImports.value = {};
  else {
    const next = { ...rememberedImports.value };
    delete next[fileName];
    rememberedImports.value = next;
  }
  try {
    if (fileName === undefined) globalThis.localStorage?.removeItem(KEY);
    else globalThis.localStorage?.setItem(KEY, JSON.stringify(rememberedImports.value));
  } catch {
    /* ignore */
  }
}

/** What reapplying a remembered record changes, in words for the banner. */
export function describeRemembered(rec: RememberedImport): string[] {
  const out: string[] = [];
  const d = rec.draft;
  const manual = (["encoding", "separator", "header", "decimal", "thousands"] as const).filter((k) => d[k].mode === "manual");
  if (manual.length) out.push(`options set by hand: ${manual.join(", ")}`);
  if (d.skipRows || d.skipFooterRows || d.commentPrefix) out.push("skipped lines / comments");
  const types = Object.entries(rec.overrides).map(([c, o]) => `${c} → ${o.type}`);
  if (types.length) out.push(`types: ${types.join(", ")}`);
  const renamed = Object.entries(rec.choices).filter(([c, ch]) => ch.include && ch.rename.trim() !== c).map(([c, ch]) => `${c} → ${ch.rename}`);
  if (renamed.length) out.push(`renamed: ${renamed.join(", ")}`);
  const excluded = Object.entries(rec.choices).filter(([, ch]) => !ch.include).map(([c]) => c);
  if (excluded.length) out.push(`not imported: ${excluded.join(", ")}`);
  if (rec.numeric.global.excess || Object.values(rec.numeric.columns).some((r) => r.excess)) out.push("rounding of extra digits");
  return out;
}
