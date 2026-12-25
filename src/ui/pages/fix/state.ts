/**
 * Fix Dataset (Plan MVP Improvement §2.8, M4.3): the 4th Data view. A Fix script is a list of steps
 * on the dataset's raw table; Run fixes applies it, scans the result again, and changes the dataset
 * **in memory** (no new dataset session element). The script itself is a session element ("Fix — …").
 * "Needs fixing" is cleared when no breaking problem remains.
 */
import { computed, signal } from "@preact/signals";
import { workspace, adoptWorkspace } from "../../store/workspace";
import { activeDataset, replaceImported, setFixState, type DatasetEntry } from "../../../workspace/workspace";
import { createDataset } from "../../../dataset/canonical";
import { fixScriptFile, fixSourceOf, reimportFixed, type FixSource } from "../../../app-core/fix";
import { defaultStep, proposeFixes, runFixSteps, type FixNote, type FixOp, type FixProposal, type FixStep, type RawTable } from "../../../preprocessing/fix/steps";
import { rawOf } from "../../../preprocessing/fix/raw-dataset";
import { sourceBytes } from "../import/state";
import { namesOfType, saveAuto, saveExplicit, type NewRecord } from "../../../registry/store";
import { FIX_DEFAULT_KEY, recordUse, rememberedValues } from "../../../remembered/store";
import { defaultName } from "../../../registry/names";
import type { FixScriptFile } from "../../../registry/formats";
import type { ImportedItem } from "../../../registry/navigate";

/** The dataset being fixed (null: the first that needs fixing, else none chosen). */
export const fixDatasetId = signal<string | null>(null);
export const fixSteps = signal<FixStep[]>([]);
/** The script's name ("" = the default "Fix — <dataset> N"). */
export const fixName = signal("");
export const fixRunning = signal(false);
export const fixResult = signal<{ ok: boolean; message: string; reasons: string[]; notes: FixNote[] } | null>(null);
export const fixSaveSkipped = signal(false);

/** Datasets in the order of the select: those that need fixing first. */
export const fixChoices = computed<DatasetEntry[]>(() => {
  const ws = workspace.value;
  const all = ws.order.map((id) => ws.datasets.get(id)!).filter(Boolean);
  return [...all.filter((e) => e.needsFixing), ...all.filter((e) => !e.needsFixing)];
});

export const fixEntry = computed<DatasetEntry | null>(() => {
  const ws = workspace.value;
  const id = fixDatasetId.value;
  if (id && ws.datasets.has(id)) return ws.datasets.get(id)!;
  return fixChoices.value.find((e) => e.needsFixing) ?? null;
});

/** The table the steps run on: as read when the file needs fixing, else the dataset's cells as text. */
export const fixTable = computed<RawTable | null>(() => {
  const e = fixEntry.value;
  if (!e) return null;
  return e.needsFixing?.raw ?? rawOf(activeDataset(workspace.value, e.id));
});

export const fixProposals = computed<FixProposal[]>(() => {
  const t = fixTable.value;
  return t ? proposeFixes(t) : [];
});

/** Column names available to a step at position `index` (renames by earlier steps included). */
export function columnsBefore(index: number): string[] {
  const t = fixTable.value;
  if (!t) return [];
  const before = fixSteps.value.slice(0, index);
  if (!before.some((s) => s.op === "renameHeaders" || s.op === "dropEmpty" || s.op === "redecode")) return t.columns;
  try {
    return runFixSteps({ columns: t.columns, rows: t.rows.slice(0, 200) }, before, sourceOf()).table.columns;
  } catch {
    return t.columns;
  }
}

export const scriptName = computed(() => {
  const e = fixEntry.value;
  return fixName.value.trim() || defaultName("fixScript", { dataset: e?.name ?? "dataset" }, namesOfType("fixScript"));
});

export function chooseDataset(id: string): void {
  fixDatasetId.value = id;
  fixResult.value = null;
}

export function addStep(op: FixOp): void {
  const cols = columnsBefore(fixSteps.value.length);
  fixSteps.value = [...fixSteps.value, defaultStep(op, cols[0] ?? "")];
}

export function addProposal(p: FixProposal): void {
  fixSteps.value = [...fixSteps.value, structuredClone(p.step)];
}

export function addAllProposals(): void {
  fixSteps.value = [...fixSteps.value, ...fixProposals.value.map((p) => structuredClone(p.step))];
}

export function updateStep(i: number, patch: Partial<FixStep>): void {
  fixSteps.value = fixSteps.value.map((s, k) => (k === i ? ({ ...s, ...patch } as FixStep) : s));
}

export function removeStep(i: number): void {
  fixSteps.value = fixSteps.value.filter((_, k) => k !== i);
}

export function moveStep(i: number, by: -1 | 1): void {
  const j = i + by;
  const list = [...fixSteps.value];
  if (j < 0 || j >= list.length) return;
  [list[i], list[j]] = [list[j]!, list[i]!];
  fixSteps.value = list;
}

/** A date cell read two ways: the user's choice is kept in the step (decisions by row). */
export function decideDate(stepIndex: number, row: number, iso: string): void {
  const s = fixSteps.value[stepIndex - 1];
  if (s?.op !== "unifyDates") return;
  updateStep(stepIndex - 1, { decisions: { ...s.decisions, [String(row)]: iso } } as Partial<FixStep>);
}

/** Decode the file's bytes again with another encoding (when the file is still in memory). */
function sourceOf(): FixSource | undefined {
  const e = fixEntry.value;
  return fixSourceOf(e ? sourceBytes.get(e.id) : undefined);
}

function fixFile(): FixScriptFile {
  return fixScriptFile(scriptName.value, fixEntry.value?.name ?? null, fixSteps.value);
}

const SAVE_KEY = "fix/script";

function fixRecord(): Omit<NewRecord, "how"> {
  const f = fixFile();
  const { createdAt: _c, ...stable } = f;
  return {
    type: "fixScript",
    source: { page: "fix", datasetName: f.datasetName, datasetFingerprint: null },
    title: f.name,
    name: f.name,
    facts: [{ label: "Steps", value: String(f.steps.length) }],
    slots: { script: stable },
  };
}

/** Save to the session: this version of the Fix script (nothing when unchanged since the last save). */
export async function saveFixScript() {
  return saveExplicit(SAVE_KEY, fixRecord());
}

/**
 * Run fixes: the steps on the raw table, then the table scanned again (comma-separated, "."
 * decimals). The dataset changes in memory; "Needs fixing" stays while the scan still fails.
 */
export async function runFixes(): Promise<boolean> {
  const e = fixEntry.value;
  const table = fixTable.value;
  if (!e || !table) return false;
  // Keep this dataset chosen once it no longer needs fixing.
  fixDatasetId.value = e.id;
  // The Fix script run is the one the page starts from next time.
  recordUse(FIX_DEFAULT_KEY, fixDefaultValues());
  fixRunning.value = true;
  try {
    let result;
    try {
      result = runFixSteps(table, fixSteps.value, sourceOf());
    } catch (err) {
      fixResult.value = { ok: false, message: (err as Error).message, reasons: [], notes: [] };
      return false;
    }
    const name = scriptName.value;
    const out = await reimportFixed(result, e.id);
    try {
      const saved = await saveAuto(SAVE_KEY, fixRecord());
      fixSaveSkipped.value = saved.skippedSameAs !== null;
    } catch {
      /* The session registry is a convenience (quota…) */
    }
    let ws = workspace.value;
    if (!out.ok) {
      // Still not importable: the reasons are shown, the dataset keeps its "Needs fixing" mark.
      if (e.needsFixing) ws = setFixState(ws, e.id, { needsFixing: { reasons: out.errors, raw: e.needsFixing.raw } });
      adoptWorkspace(ws);
      fixResult.value = { ok: false, message: "", reasons: out.errors, notes: result.notes };
      return false;
    }
    let ds = out.commit.dataset;
    const version = e.versions.length > 1 || e.needsFixing === undefined ? Math.max(...e.versions.map((v) => v.version)) + 1 : 1;
    if (ds.version !== version) ds = await createDataset({ id: e.id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
    ws = replaceImported(ws, e.id, ds);
    ws = setFixState(ws, e.id, { needsFixing: null, fixedBy: name });
    adoptWorkspace(ws);
    fixResult.value = { ok: true, message: name, reasons: [], notes: result.notes };
    return true;
  } finally {
    fixRunning.value = false;
  }
}

/** A Fix script opened from a file. */
export function loadFixScript(v: FixScriptFile): void {
  fixSteps.value = Array.isArray(v.steps) ? structuredClone(v.steps) : [];
  fixName.value = v.name ?? "";
  fixResult.value = null;
}

export function importFixItems(items: ImportedItem[]): boolean {
  const it = items.find((i) => i.format === "spinoml-fix-script");
  if (!it) return false;
  loadFixScript(it.value as FixScriptFile);
  return true;
}

export function resetFix(): void {
  fixDatasetId.value = null;
  fixSteps.value = [];
  fixName.value = "";
  fixResult.value = null;
}

interface FixSnapshot {
  datasetId: string | null;
  steps: FixStep[];
  name: string;
}

/** The Fix script as remembered values: its steps (the software's default is an empty script). */
export const SOFTWARE_FIX_DEFAULT: Record<string, unknown> = { steps: [] };
export function fixDefaultValues(): Record<string, unknown> {
  return { steps: fixSteps.value };
}

/** Put remembered (or the software's) values back into the Fix script. */
export function applyFixDefault(v: Record<string, unknown>): void {
  fixSteps.value = Array.isArray(v.steps) ? (structuredClone(v.steps) as FixStep[]) : [];
}

/** The page opens on the Fix script used last time, when the script is still empty. */
export function startFromRemembered(): void {
  const r = rememberedValues.value[FIX_DEFAULT_KEY];
  if (r && !fixSteps.value.length) applyFixDefault(r);
}
