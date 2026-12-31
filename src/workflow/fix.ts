/**
 * Fixing a dataset: the Fix steps on the raw table, then the table scanned again (comma-separated, "."
 * decimals, the types the steps decided). Pure: no file is read or written.
 */
import { importCsvBytes, type ImportFileResult } from "../preprocessing/import/import-file";
import { FACTORY_IMPORT_SETTINGS } from "../preprocessing/import/settings";
import { runFixSteps, tableToCsv, type FixResult, type FixStep, type RawTable } from "../preprocessing/fix/steps";
import { createDataset } from "../dataset/canonical";
import type { StoredColumnType } from "../dataset/types";
import { isNumericType } from "../pipeline/schema";
import { ARTIFACT_FORMAT_VERSION, type FixScriptFile } from "../registry/formats";

/** The fixed table scanned again, under the dataset's id: the types the steps decided, then those the file was read with; failures become missing, a word such as "NA" that no step made missing stays, and rows left empty are kept. */
export async function reimportFixed(result: FixResult, datasetId: string, chosen: Record<string, { type: StoredColumnType }> = {}): Promise<ImportFileResult> {
  const bytes = new TextEncoder().encode(tableToCsv(result.table));
  const types = { ...Object.fromEntries(Object.entries(chosen).filter(([k]) => result.table.columns.includes(k)).map(([k, o]) => [k, o.type])), ...result.types };
  const overrides = Object.entries(types).map(([columnName, storedType]) => ({ columnName, storedType, convertFailuresToMissing: true }));
  const r = await importCsvBytes(bytes, { ...FACTORY_IMPORT_SETTINGS, encoding: "utf-8", separator: ",", header: "present", decimal: ".", thousands: null, numericAffixes: "off", missingTokens: [""], keepEmptyRows: true }, { datasetId, raggedPolicy: "reject", idColumnPolicy: "do_not_delete", overrides });
  if (!r.ok || !Object.keys(result.units).length) return r;
  // The unit that the steps took away from the numbers stays known: new data in another one are refused.
  const ds = r.commit.dataset;
  const columns = ds.columns.map((c) => (Object.hasOwn(result.units, c.meta.name) && isNumericType(c.meta.storedType) ? { ...c, meta: { ...c.meta, numericAffix: { prefix: "", suffix: result.units[c.meta.name]! } } } : c));
  return { ...r, commit: { ...r.commit, dataset: await createDataset({ id: ds.id, columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version: ds.version, ...(ds.rowProvenance ? { rowProvenance: ds.rowProvenance } : {}) }) } };
}

/** Fix steps, then the scan again (throws FixError when a step cannot run). */
export async function runFixCore(table: RawTable, steps: readonly FixStep[], datasetId: string, chosen?: Record<string, { type: StoredColumnType }>): Promise<{ result: FixResult; imported: ImportFileResult }> {
  const result = runFixSteps(table, steps);
  return { result, imported: await reimportFixed(result, datasetId, chosen) };
}

/** A Fix script file (`spinoml-fix-script`). */
export function fixScriptFile(name: string, datasetName: string | null, steps: FixStep[], createdAt: string = new Date().toISOString()): FixScriptFile {
  return { format: "spinoml-fix-script", formatVersion: ARTIFACT_FORMAT_VERSION, name, datasetName, steps, createdAt };
}
