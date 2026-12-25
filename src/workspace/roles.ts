/**
 * Column roles (Audit 05 P-G2): analysis decisions stored OUTSIDE ColumnMeta.
 * `ColumnMeta.identifierLike` stays the import inference only; the `id` role
 * defaults from it and the user can always override.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";

export const ROLES = [
  "feature",
  "target",
  "id",
  "group",
  "time",
  "weight",
  "stratify",
  "exclude",
] as const;

export type Role = (typeof ROLES)[number];

/** columnId → role. Every column of the dataset has exactly one role. */
export type RoleMap = Readonly<Record<string, Role>>;

/** Roles at most one column may hold. `target` may be several (multi-output). */
export const SINGLE_COLUMN_ROLES: ReadonlySet<Role> = new Set(["group", "time", "weight", "stratify"]);

export interface RoleIssue {
  severity: "error" | "warning";
  columnId?: string;
  message: string;
}

/** Defaults: identifier-like columns → id, everything else → feature. */
export function defaultRoles(ds: CanonicalDataset): RoleMap {
  const out: Record<string, Role> = {};
  for (const c of ds.columns) out[c.meta.id] = c.meta.identifierLike ? "id" : "feature";
  return out;
}

/**
 * Roles for a new version of a dataset: columns that still exist keep their
 * role, new columns get the default, removed columns are dropped.
 */
export function reconcileRoles(previous: RoleMap, ds: CanonicalDataset): RoleMap {
  const defaults = defaultRoles(ds);
  const out: Record<string, Role> = {};
  for (const c of ds.columns) out[c.meta.id] = previous[c.meta.id] ?? defaults[c.meta.id]!;
  return out;
}

/**
 * Assign `role` to `columnId`. For single-column roles the previous holder
 * becomes a feature and is reported in `displaced` (never silent).
 */
export function setColumnRole(
  roles: RoleMap,
  columnId: string,
  role: Role,
): { roles: RoleMap; displaced: string[] } {
  if (!(columnId in roles)) throw new Error(`Unknown column id: ${columnId}`);
  const out: Record<string, Role> = { ...roles };
  const displaced: string[] = [];
  if (SINGLE_COLUMN_ROLES.has(role)) {
    for (const [id, r] of Object.entries(out)) {
      if (r === role && id !== columnId) {
        out[id] = "feature";
        displaced.push(id);
      }
    }
  }
  out[columnId] = role;
  return { roles: out, displaced };
}

/** Column ids holding `role`, in dataset column order. */
export function columnsWithRole(ds: CanonicalDataset, roles: RoleMap, role: Role): string[] {
  return ds.columns.filter((c) => roles[c.meta.id] === role).map((c) => c.meta.id);
}

function numericValues(col: ColumnData): number[] | null {
  const t = col.meta.storedType;
  if (t !== "Float" && t !== "Integer" && t !== "Boolean") return null;
  return col.values.map((v) => (typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : (v as number)));
}

/** Consistency checks shown next to the role editor and before training. */
export function validateRoles(ds: CanonicalDataset, roles: RoleMap): RoleIssue[] {
  const issues: RoleIssue[] = [];
  const byId = new Map(ds.columns.map((c) => [c.meta.id, c]));
  for (const id of Object.keys(roles)) {
    if (!byId.has(id)) issues.push({ severity: "error", columnId: id, message: `Role set on a column that does not exist (${id}).` });
  }
  for (const c of ds.columns) {
    if (!(c.meta.id in roles)) {
      issues.push({ severity: "error", columnId: c.meta.id, message: `Column "${c.meta.name}" has no role.` });
    }
  }
  for (const role of SINGLE_COLUMN_ROLES) {
    const holders = columnsWithRole(ds, roles, role);
    if (holders.length > 1) {
      issues.push({ severity: "error", message: `Only one column can be the ${role} column (${holders.length} are).` });
    }
  }
  for (const c of ds.columns) {
    const role = roles[c.meta.id];
    const name = c.meta.name;
    const missing = c.valid.filter((v) => !v).length;
    if (role === "weight") {
      const v = numericValues(c);
      if (!v) {
        issues.push({ severity: "error", columnId: c.meta.id, message: `Weight column "${name}" must be numeric.` });
      } else {
        if (missing) issues.push({ severity: "error", columnId: c.meta.id, message: `Weight column "${name}" has ${missing} missing value(s).` });
        if (v.some((x, i) => c.valid[i] && (!Number.isFinite(x) || x < 0))) {
          issues.push({ severity: "error", columnId: c.meta.id, message: `Weights in "${name}" must be finite and ≥ 0.` });
        }
        if (v.every((x, i) => !c.valid[i] || x === 0)) {
          issues.push({ severity: "error", columnId: c.meta.id, message: `All weights in "${name}" are zero.` });
        }
      }
    }
    if (role === "time") {
      const t = c.meta.storedType;
      if (t !== "Date" && t !== "Datetime" && t !== "Integer" && t !== "Float") {
        issues.push({ severity: "error", columnId: c.meta.id, message: `Time/order column "${name}" must be a date, datetime or number.` });
      }
      if (missing) issues.push({ severity: "warning", columnId: c.meta.id, message: `Time/order column "${name}" has ${missing} missing value(s): those rows cannot be ordered.` });
    }
    if (role === "group" && missing) {
      issues.push({ severity: "warning", columnId: c.meta.id, message: `Group column "${name}" has ${missing} missing value(s).` });
    }
    if (role === "stratify") {
      const distinct = new Set(c.values.filter((_, i) => c.valid[i]).map(String)).size;
      if (c.meta.storedType === "Float" && distinct > 20) {
        issues.push({ severity: "warning", columnId: c.meta.id, message: `Stratifying on continuous "${name}" (${distinct} values): bin it first.` });
      }
    }
    if (role === "id") {
      const vals = c.values.filter((_, i) => c.valid[i]).map(String);
      if (new Set(vals).size !== vals.length) {
        issues.push({ severity: "warning", columnId: c.meta.id, message: `ID column "${name}" has repeated values (is it a group column?).` });
      }
    }
    if (role === "target" && missing) {
      issues.push({ severity: "warning", columnId: c.meta.id, message: `Target "${name}" has ${missing} missing value(s): those rows are dropped for supervised training.` });
    }
  }
  if (columnsWithRole(ds, roles, "target").length === 0) {
    issues.push({ severity: "warning", message: "No target column: only unsupervised analyses are possible." });
  }
  if (columnsWithRole(ds, roles, "feature").length === 0) {
    issues.push({ severity: "warning", message: "No feature column." });
  }
  return issues;
}
