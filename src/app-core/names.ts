/**
 * File naming (UI plan U4.5): download names, file-name parts, numbered names. Shared by the
 * website and the Node.js SDK (pure: no UI, no browser API).
 */
import type { ElementType } from "../registry/formats";

/** `yyyymmdd-hhmm` in local time, for file names. */
export function stamp(d: Date = new Date()): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
}

/** File-name part: letters of any language, digits, spaces, `. _ -` only (other characters dropped). */
export function safeNamePart(s: string): string {
  return s
    .normalize("NFC")
    .replace(/[^\p{L}\p{N} ._-]+/gu, "_")
    .replace(/_+/g, "_")
    .replace(/^[ ._]+|[ ._]+$/g, "")
    .slice(0, 80) || "file";
}

/**
 * Unified download name (UI plan U4.5): `<dataset>_v<version>_<operation>_<yyyymmdd-hhmm>.<ext>`.
 * Missing parts are left out.
 */
export function downloadName(p: { dataset?: string | null; version?: number | null; operation?: string | null; ext: string; at?: Date }): string {
  const parts: string[] = [];
  if (p.dataset) parts.push(safeNamePart(p.dataset.replace(/\.(csv|tsv|txt)$/i, "")));
  if (p.version !== null && p.version !== undefined) parts.push(`v${p.version}`);
  if (p.operation) parts.push(safeNamePart(p.operation));
  parts.push(stamp(p.at ?? new Date()));
  return `${parts.join("_")}.${p.ext.replace(/^\./, "")}`;
}

/** Words used in file names for each element type. */
export const TYPE_WORD: Record<ElementType, string> = {
  script: "script",
  model: "model",
  training: "trained-model",
  prediction: "predictions",
  plot: "plot",
  dataset: "dataset",
  fixScript: "fix-script",
  scriptRun: "script-run",
  trainingConfig: "training-config",
  trainingRun: "training-run",
  predictionConfig: "prediction-config",
  predictionOutputs: "prediction-outputs",
  performanceReport: "report",
  visualization: "plot",
};

/** Name part: letters of any language, digits, `-` (spaces and other characters become `-`). */
export function namePart(s: string): string {
  return safeNamePart(s.replace(/\.(csv|tsv|txt|json|zip)$/i, ""))
    .replace(/[ ._]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 40);
}

/** `spinoml_<type>_<subject>_<detail>_<yyyymmdd-hhmm>.<ext>`: every downloaded element says what it is. */
export function fileName(p: { type: string; subject?: string | null; detail?: string | null; ext: string; at?: Date }): string {
  const parts = ["spinoml", namePart(p.type)];
  if (p.subject) parts.push(namePart(p.subject));
  if (p.detail) parts.push(namePart(p.detail));
  parts.push(stamp(p.at ?? new Date()));
  return `${parts.filter(Boolean).join("_")}.${p.ext.replace(/^\./, "")}`;
}

/** "sales.csv" → "sales 2.csv", "sales 3.csv"… the first name free in the session. */
export function numberedFileName(name: string, taken: ReadonlySet<string>): string {
  const m = /^(.*?)(\.[^.]*)?$/.exec(name)!;
  const stem = m[1] || name;
  const ext = m[2] ?? "";
  for (let n = 2; ; n++) if (!taken.has(`${stem} ${n}${ext}`)) return `${stem} ${n}${ext}`;
}

