/**
 * Datasets brought from the session or from an entry's ZIP join the session as imported datasets
 * (MVP plan M9: a script-run ZIP comes with its datasets). A dataset already in the session (same
 * content) is not added twice.
 */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset } from "../../dataset/types";
import { activeDataset, addImportedDataset } from "../../workspace/workspace";
import { uniqueDatasetId } from "../pages/import/run-import";
import { adoptWorkspace, workspace } from "./workspace";

export async function addDatasetsToSession(list: ReadonlyArray<{ name: string; dataset: CanonicalDataset }>): Promise<string[]> {
  let ws = workspace.value;
  const have = new Set<string>();
  for (const id of ws.order) {
    try {
      have.add(activeDataset(ws, id).fingerprint);
    } catch {
      // An entry without an active version: nothing to compare.
    }
  }
  const added: string[] = [];
  for (const { name, dataset } of list) {
    if (have.has(dataset.fingerprint)) continue;
    const id = uniqueDatasetId(ws, name);
    const ds = id === dataset.id ? dataset : await createDataset({ id, columns: dataset.columns, rowCount: dataset.rowIds.length, rowIds: dataset.rowIds });
    ws = addImportedDataset(ws, { name, dataset: ds }).workspace;
    have.add(dataset.fingerprint);
    added.push(id);
  }
  if (added.length) adoptWorkspace(ws);
  return added;
}
