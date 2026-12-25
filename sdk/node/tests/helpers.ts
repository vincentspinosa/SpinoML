/** Shared by the SDK tests: the repository root, the website's engine loader, small datasets. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { engineIdentity, instantiateEngine } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { importCsvBytes } from "../../../src/preprocessing/import/import-file";
import type { CanonicalDataset } from "../../../src/dataset/types";
import { defaultRoles, type RoleMap } from "../../../src/workspace/roles";

export const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");

/** The engine as the unit tests load it (tests/unit/*: instantiateEngine on build/spinoml-engine.wasm). */
export async function unitTestEngine(): Promise<{ ex: EngineExports; identity: string }> {
  const st = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error(st.causes.join("; "));
  return { ex: st.exports, identity: engineIdentity(st.exports) };
}

export function numericCsv(n: number, seed = 0): string {
  const lines = ["x1,x2,x3,y"];
  for (let i = 0; i < n; i++) {
    const x1 = Math.sin((i + seed) * 0.37) * 3;
    const x2 = Math.cos((i + seed) * 0.11) * 2;
    const x3 = (((i + seed) * 7) % 13) / 4;
    lines.push([x1, x2, x3, 2 * x1 - x2 + 0.5 * x3 + Math.cos(i * 0.9) * 0.4].map((v) => v.toFixed(4)).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export async function dataset(text: string, id = "d"): Promise<CanonicalDataset> {
  const r = await importCsvBytes(new TextEncoder().encode(text), {}, { datasetId: id, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
  if (!r.ok) throw new Error(r.errors.join("; "));
  return r.commit.dataset;
}

export function rolesWithTarget(ds: CanonicalDataset, target: string): RoleMap {
  const base = defaultRoles(ds);
  return Object.fromEntries(ds.columns.map((c) => [c.meta.id, c.meta.name === target ? "target" : (base[c.meta.id] ?? "feature")])) as RoleMap;
}
