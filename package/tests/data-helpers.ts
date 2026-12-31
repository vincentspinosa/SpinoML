/** Shared by the dataset tests: the import of the core, and the CSV fixtures. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { defaultReadingOptions, isBreaking, runImport, datasetIdOf, type ImportOutcome } from "../../src/workflow/import";
import { repoRoot } from "./helpers";

export const edgeDir = path.join(repoRoot, "tests/fixtures/csv-edge");
export const edgeFiles = fs.readdirSync(edgeDir).filter((f) => f.endsWith(".csv")).sort();
export const tutorialFile = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");

/** What the import of the core does with these bytes and its default settings. */
export async function viaCore(bytes: Uint8Array, fileName: string): Promise<{ out: ImportOutcome; id: string; breaking: boolean }> {
  const id = datasetIdOf(fileName);
  const out = await runImport(bytes, defaultReadingOptions(), id);
  return { out, id, breaking: isBreaking(out) };
}

export function tmpDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), `spinoml-${prefix}-`));
}

export function writeFile(dir: string, name: string, data: string | Uint8Array): string {
  const p = path.join(dir, name);
  fs.writeFileSync(p, data);
  return p;
}
