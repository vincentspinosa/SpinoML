/**
 * Quick scan+commit of a CSV for batch predict (factory import defaults).
 */

import { scanDataset } from "../preprocessing/import/scan";
import { commitScan } from "../preprocessing/import/commit";
import type { CanonicalDataset } from "../dataset/types";

export type CommitCsvResult =
  | { ok: true; dataset: CanonicalDataset }
  | { ok: false; reason: string };

export async function commitCsvForPredict(
  text: string,
  datasetId = "batch-predict",
): Promise<CommitCsvResult> {
  let scan;
  try {
    scan = scanDataset(text, { separator: ",", header: "auto" });
  } catch (e) {
    return {
      ok: false,
      reason: `CSV scan failed: ${e instanceof Error ? e.message : String(e)}`,
    };
  }
  if (scan.blockedByRagged) {
    return {
      ok: false,
      reason: "CSV has ragged rows — fix or choose pad/reject on Import before batch predict.",
    };
  }
  const result = await commitScan(scan, {
    datasetId,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) {
    return {
      ok: false,
      reason: `CSV commit refused: ${result.errors.join("; ")}`,
    };
  }
  return { ok: true, dataset: result.dataset };
}
