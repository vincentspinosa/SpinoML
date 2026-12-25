/** Datasets and roles for annex suites that run whole experiments (search, model files). */
import { createDataset } from "../../../../src/dataset/canonical";
import type { ColumnData } from "../../../../src/dataset/types";
import type { RoleMap } from "../../../../src/workspace/roles";
import { loadCorpus } from "../../corpus";
import { classIds } from "../../predictions/metrics/supervised.shared";

const fcol = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)].sort() }, values: v, valid: v.map(() => true) });

/** Class ids are written as labels "c000", "c001"… (sorted like the ids). */
export const label = (id: number) => `c${String(id).padStart(3, "0")}`;

/** target: "numeric" (regression), "classes" (classification) or "none" (unsupervised). */
export async function experimentData(corpus: string, target: "numeric" | "classes" | "none") {
  const t = loadCorpus(corpus);
  const X = t.matrix();
  const y = target === "classes" ? classIds(corpus).y : target === "numeric" ? t.numeric(t.entry.target!).map((v) => v!) : [];
  const cols = Array.from({ length: X[0]!.length }, (_, j) => fcol(`x${j}`, X.map((r) => r[j]!)));
  const ycol = target === "classes" ? [scol("y", y.map(label))] : target === "numeric" ? [fcol("y", y)] : [];
  const dataset = await createDataset({ id: corpus, rowCount: X.length, columns: [...cols, ...ycol] });
  const roles: RoleMap = Object.fromEntries([...cols.map((c) => [c.meta.id, "feature"]), ...(ycol.length ? [["y", "target"]] : [])]);
  return { X, y, dataset, roles };
}
