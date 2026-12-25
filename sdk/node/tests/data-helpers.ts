/** Shared by the dataset tests: the No-Code Import page's own path, and the CSV fixtures. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { defaultDraftSettings, isBreaking, runImport, uniqueDatasetId, type ImportOutcome } from "../../../src/app-core/import";
import type { Workspace } from "../../../src/workspace/workspace";
import { repoRoot } from "./helpers";

export const edgeDir = path.join(repoRoot, "tests/fixtures/csv-edge");
export const edgeFiles = fs.readdirSync(edgeDir).filter((f) => f.endsWith(".csv")).sort();
export const tutorialFile = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");

/** What No-Code's Import page does with these bytes and its default settings. */
export async function noCode(bytes: Uint8Array, fileName: string): Promise<{ out: ImportOutcome; id: string; breaking: boolean }> {
  const id = uniqueDatasetId({ datasets: new Map() } as unknown as Workspace, fileName);
  const out = await runImport(bytes, defaultDraftSettings(), {}, id);
  return { out, id, breaking: isBreaking(out) };
}

export function tmpDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), `spinoml-sdk-${prefix}-`));
}

export function writeFile(dir: string, name: string, data: string | Uint8Array): string {
  const p = path.join(dir, name);
  fs.writeFileSync(p, data);
  return p;
}
