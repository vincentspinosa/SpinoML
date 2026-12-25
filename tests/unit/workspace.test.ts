/** Phase 4: workspace (datasets, versions, roles, lineage) and project round trip. */
import { describe, expect, it } from "vitest";
import { importCsvBytes } from "../../src/preprocessing/import/import-file";
import { deleteColumns } from "../../src/preprocessing/ops/structural";
import { createDataset } from "../../src/dataset/canonical";
import { buildProject } from "../../src/project/project";
import {
  activeDataset,
  addDerivedDataset,
  addImportedDataset,
  commitVersion,
  createWorkspace,
  lineageChain,
  loadWorkspaceProject,
  removeDataset,
  saveWorkspaceProject,
  setActiveVersion,
  setRole,
  validateRoles,
  WorkspaceError,
  type Workspace,
} from "../../src/workspace";

const enc = (s: string) => new TextEncoder().encode(s);
const opts = (id: string) => ({ datasetId: id, raggedPolicy: "reject" as const, idColumnPolicy: "do_not_delete" as const });

async function imported(id: string, csv: string) {
  const r = await importCsvBytes(enc(csv), { encoding: "auto" }, opts(id));
  if (!r.ok) throw new Error(r.errors.join(";"));
  return r;
}

const CSV = "customer_id;age;income;city;churn;w\n1;34;1 200,5;Lyon;oui;1\n2;51;980,0;Paris;non;2\n3;29;2 310,0;Lyon;non;1\n4;45;1 500,0;Nice;oui;0,5\n";

describe("workspace", () => {
  it("imports with default roles from inference; roles live outside ColumnMeta", async () => {
    const r = await imported("customers", CSV);
    const { workspace: ws, entry } = addImportedDataset(createWorkspace(), {
      name: "Customers",
      dataset: r.commit.dataset,
      importRecord: { settings: r.resolved, detections: r.detections, source: { fileName: "c.csv", byteLength: CSV.length, sha256: null } },
    });
    const ds = activeDataset(ws, "customers");
    const idOf = (n: string) => ds.columns.find((c) => c.meta.name === n)!.meta.id;
    expect(entry.roles[idOf("customer_id")]).toBe("id");
    expect(entry.roles[idOf("income")]).toBe("feature");
    expect(entry.importRecord?.settings).toMatchObject({ separator: ";", decimal: ",", thousands: " " });
    expect("role" in ds.columns[0]!.meta).toBe(false);
  });

  it("single-column roles displace the previous holder (reported); validation catches bad roles", async () => {
    const r = await imported("c", CSV);
    let ws: Workspace = addImportedDataset(createWorkspace(), { name: "C", dataset: r.commit.dataset }).workspace;
    const ds = activeDataset(ws, "c");
    const idOf = (n: string) => ds.columns.find((c) => c.meta.name === n)!.meta.id;
    ws = setRole(ws, "c", idOf("churn"), "target").workspace;
    ws = setRole(ws, "c", idOf("w"), "weight").workspace;
    const moved = setRole(ws, "c", idOf("age"), "weight");
    expect(moved.displaced).toEqual([idOf("w")]);
    expect(moved.workspace.datasets.get("c")!.roles[idOf("w")]).toBe("feature");
    // City as weight: not numeric → error. Age as time: fine (numeric).
    const bad = setRole(ws, "c", idOf("city"), "weight").workspace;
    const issues = validateRoles(ds, bad.datasets.get("c")!.roles);
    expect(issues.some((i) => i.severity === "error" && i.message.includes("must be numeric"))).toBe(true);
    const ok = validateRoles(ds, ws.datasets.get("c")!.roles);
    expect(ok.filter((i) => i.severity === "error")).toEqual([]);
  });

  it("versions: commit, roles reconciled, go back; derived datasets carry lineage", async () => {
    const r = await imported("c", CSV);
    let ws: Workspace = addImportedDataset(createWorkspace(), { name: "C", dataset: r.commit.dataset }).workspace;
    const v1 = activeDataset(ws, "c");
    const cityId = v1.columns.find((c) => c.meta.name === "city")!.meta.id;
    const churnId = v1.columns.find((c) => c.meta.name === "churn")!.meta.id;
    ws = setRole(ws, "c", churnId, "target").workspace;
    const v2 = await deleteColumns(v1, [cityId]);
    ws = commitVersion(ws, "c", v2, { note: "drop city", scriptId: "s1", stepIndex: 0 });
    let e = ws.datasets.get("c")!;
    expect(e.activeVersion).toBe(v2.version);
    expect(cityId in e.roles).toBe(false);
    expect(e.roles[churnId]).toBe("target"); // kept across versions
    ws = setActiveVersion(ws, "c", v1.version);
    e = ws.datasets.get("c")!;
    expect(e.roles[cityId]).toBe("feature");
    expect(() => commitVersion(ws, "c", v2)).toThrow(WorkspaceError); // same version twice

    const train = await createDataset({
      id: "c_train",
      columns: v1.columns.map((c) => ({ ...c, valid: c.valid.slice(0, 3), values: c.values.slice(0, 3) as typeof c.values })),
      rowCount: 3,
      rowIds: v1.rowIds.slice(0, 3),
      parentFingerprint: v1.fingerprint,
    });
    ws = addDerivedDataset(ws, { name: "C train", dataset: train, parentId: "c", origin: "partition", partition: "train" }).workspace;
    expect(ws.datasets.get("c_train")!.roles[churnId]).toBe("target");
    expect(lineageChain(ws, "c_train")).toEqual([
      { id: "c_train", version: 1 },
      { id: "c", version: v1.version },
    ]);
    expect(() => removeDataset(ws, "c")).toThrow(/derived/);
    expect(removeDataset(ws, "c", { force: true }).order).toEqual(["c_train"]);
  });

  it("project ZIP round trip keeps versions, roles, lineage and import settings", async () => {
    const r = await imported("c", CSV);
    let ws: Workspace = addImportedDataset(createWorkspace(), {
      name: "C",
      dataset: r.commit.dataset,
      importRecord: { settings: r.resolved, source: { fileName: "c.csv", byteLength: 10, sha256: null } },
      createdAt: "2026-01-01T00:00:00.000Z",
    }).workspace;
    const v1 = activeDataset(ws, "c");
    const churnId = v1.columns.find((c) => c.meta.name === "churn")!.meta.id;
    ws = setRole(ws, "c", churnId, "target").workspace;
    ws = commitVersion(ws, "c", await deleteColumns(v1, [v1.columns[3]!.meta.id]), { createdAt: "2026-01-02T00:00:00.000Z" });
    const bytes = await saveWorkspaceProject(ws, { name: "p", createdAt: "2026-01-03T00:00:00.000Z" });
    const back = (await loadWorkspaceProject(bytes)).workspace;
    expect(back.order).toEqual(ws.order);
    const a = ws.datasets.get("c")!;
    const b = back.datasets.get("c")!;
    expect(b.roles).toEqual(a.roles);
    expect(b.activeVersion).toBe(a.activeVersion);
    expect(b.versions.map((v) => v.dataset.fingerprint)).toEqual(a.versions.map((v) => v.dataset.fingerprint));
    expect(b.importRecord).toEqual(a.importRecord);
    // Active-only export keeps one version.
    const slim = await loadWorkspaceProject(await saveWorkspaceProject(ws, { name: "p", versions: "active" }));
    expect(slim.workspace.datasets.get("c")!.versions).toHaveLength(1);
    // A project without workspace.json is refused by the loader.
    const { zipBytes } = await buildProject({ name: "x" });
    await expect(loadWorkspaceProject(zipBytes)).rejects.toThrow(/workspace.json/);
  });
});
