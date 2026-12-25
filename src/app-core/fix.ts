/**
 * Fix Dataset core (Plan MVP Improvement §2.8), shared by the website and the Node.js SDK: the Fix
 * steps on the raw table, then the table scanned again (comma-separated, "." decimals, the types the
 * steps decided). Pure: no UI, no browser API.
 */
import { decodeCsvBytes, type ImportEncoding } from "../preprocessing/import/encoding";
import { scanDataset } from "../preprocessing/import/scan";
import { importCsvBytes, type ImportFileResult } from "../preprocessing/import/import-file";
import { FACTORY_IMPORT_SETTINGS } from "../preprocessing/import/settings";
import { FixError, runFixSteps, tableToCsv, type FixResult, type FixStep, type RawTable } from "../preprocessing/fix/steps";
import { ARTIFACT_FORMAT_VERSION, type FixScriptFile } from "../registry/formats";

/** The file's bytes, decoded again with another encoding (the "Re-decode" step). */
export interface FixSource {
  bytes: Uint8Array;
  decode: (bytes: Uint8Array, encoding: string) => RawTable;
}

/** The source of a dataset whose file bytes are still in memory (undefined: not available). */
export function fixSourceOf(bytes: Uint8Array | undefined): FixSource | undefined {
  if (!bytes) return undefined;
  return {
    bytes,
    decode: (b, encoding) => {
      const d = decodeCsvBytes(b, encoding as ImportEncoding);
      if (!d.ok) throw new FixError(d.reason);
      const scan = scanDataset(d.text, { separator: "", header: "auto" });
      return { columns: [...scan.columnNames], rows: scan.rows.map((r) => [...r]) };
    },
  };
}

/** The fixed table scanned again, under the dataset's id (the steps' types are kept; failures become missing). */
export function reimportFixed(result: FixResult, datasetId: string): Promise<ImportFileResult> {
  const bytes = new TextEncoder().encode(tableToCsv(result.table));
  const overrides = Object.entries(result.types).map(([columnName, storedType]) => ({ columnName, storedType, convertFailuresToMissing: true }));
  return importCsvBytes(bytes, { ...FACTORY_IMPORT_SETTINGS, encoding: "utf-8", separator: ",", header: "present", decimal: ".", thousands: null, numericAffixes: "off" }, { datasetId, raggedPolicy: "reject", idColumnPolicy: "do_not_delete", overrides });
}

/** Fix steps, then the scan again (throws FixError when a step cannot run). */
export async function runFixCore(table: RawTable, steps: readonly FixStep[], source: FixSource | undefined, datasetId: string): Promise<{ result: FixResult; imported: ImportFileResult }> {
  const result = runFixSteps(table, steps, source);
  return { result, imported: await reimportFixed(result, datasetId) };
}

/** A Fix script file (`spinoml-fix-script`). */
export function fixScriptFile(name: string, datasetName: string | null, steps: FixStep[], createdAt: string = new Date().toISOString()): FixScriptFile {
  return { format: "spinoml-fix-script", formatVersion: ARTIFACT_FORMAT_VERSION, name, datasetName, steps, createdAt };
}
