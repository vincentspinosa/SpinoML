/**
 * One-call import from bytes + ImportSettings: decode → scan →
 * commit, every "auto" resolved with its detection kept. The returned
 * ResolvedImportSettings re-imports the same bytes to the same dataset.
 */
import { commitScan, type CommitOptions, type CommitResult } from "./commit";
import { decodeCsvBytes, detectEncoding, type ImportEncoding } from "./encoding";
import { scanDataset, type ScanResult } from "./scan";
import type { ImportDetections, ImportSettings, ResolvedImportSettings } from "./settings";
import { FACTORY_IMPORT_SETTINGS } from "./settings";

export type ImportFileResult =
  | {
      ok: true;
      scan: ScanResult;
      commit: Extract<CommitResult, { ok: true }>;
      resolved: ResolvedImportSettings;
      detections: ImportDetections;
    }
  | { ok: false; stage: "decode" | "commit"; errors: string[]; scan?: ScanResult };

export async function importCsvBytes(
  bytes: Uint8Array,
  settings: Partial<ImportSettings> & { keepEmptyRows?: boolean },
  commit: Pick<CommitOptions, "datasetId" | "raggedPolicy" | "idColumnPolicy" | "selectedIdColumn" | "overrides" | "numericPolicy">,
): Promise<ImportFileResult> {
  const { keepEmptyRows = false, ...given } = settings;
  const s: ImportSettings = { ...FACTORY_IMPORT_SETTINGS, ...given };
  let encoding: ImportEncoding;
  let encDetection: ImportDetections["encoding"];
  if (s.encoding === "auto") {
    encDetection = detectEncoding(bytes);
    encoding = encDetection.value;
  } else {
    encoding = s.encoding;
  }
  const decoded = decodeCsvBytes(bytes, encoding);
  if (!decoded.ok) return { ok: false, stage: "decode", errors: [decoded.reason] };

  const scan = scanDataset(decoded.text, {
    separator: s.separator === "auto" ? "" : s.separator,
    header: s.header,
    missingTokens: s.missingTokens,
    trim: s.trim,
    quoteChar: s.quoteChar,
    escapeChar: s.escapeChar,
    skipRows: s.skipRows,
    skipFooterRows: s.skipFooterRows,
    commentPrefix: s.commentPrefix,
    keepEmptyRows,
  });
  const result = await commitScan(scan, {
    ...commit,
    dateFormat: s.dateFormat,
    format: {
      decimal: s.decimal,
      thousands: s.thousands,
      columnMissingTokens: s.columnMissingTokens,
      booleanTokens: s.booleanTokens,
      columnBooleanTokens: s.columnBooleanTokens,
      numericAffixes: s.numericAffixes,
      columnDateFormats: s.columnDateFormats,
    },
  });
  if (!result.ok) return { ok: false, stage: "commit", errors: result.errors, scan };

  const detections: ImportDetections = {
    ...result.detections,
    ...(encDetection ? { encoding: encDetection } : {}),
    ...(scan.detections.separator ? { separator: scan.detections.separator } : {}),
    ...(scan.detections.header ? { header: scan.detections.header } : {}),
  };
  const resolved: ResolvedImportSettings = {
    ...s,
    encoding,
    separator: scan.separator,
    header: scan.headerPresent ? "present" : "absent",
    decimal: result.resolvedFormat.decimal,
    thousands: result.resolvedFormat.thousands,
    booleanTokens: result.resolvedFormat.booleanTokens,
    numericAffixes: result.resolvedFormat.numericAffixes,
  };
  return { ok: true, scan, commit: result, resolved, detections };
}
