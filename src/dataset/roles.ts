/**
 * Column roles: analysis decisions stored OUTSIDE ColumnMeta.
 * `ColumnMeta.identifierLike` stays the import inference only; the `id` role
 * defaults from it and can always be given.
 */
import type { CanonicalDataset } from "./types";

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
export const SINGLE_COLUMN_ROLES: ReadonlySet<Role> = new Set(["target", "group", "time", "weight", "stratify"]);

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
