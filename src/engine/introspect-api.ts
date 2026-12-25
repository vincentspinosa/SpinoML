/** Wrappers for engines/assembly/introspect.ts (engines plan 6.1). No JS numerical fallback. */
import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32, writeTreeNodes } from "./memory";

export class IntrospectError extends Error {
  constructor(code: number, label: string) {
    super(`Wasm ${label} failed with code ${code}`);
    this.name = "IntrospectError";
  }
}

function f64s(ex: EngineExports, v: ArrayLike<number>): number {
  const p = alloc(ex, Math.max(1, v.length) * 8);
  if (v.length) writeF64(ex, p, Array.from(v));
  return p;
}

/**
 * Impurity-based importances of one tree (roots = [root]) or a forest (all
 * roots), as scikit-learn feature_importances_ for unweighted fits.
 */
export function treeImportances(
  ex: EngineExports,
  fit: { nodes: number[]; nodeCount: number; impurities?: number[]; nodeWeights?: number[]; nFeatures: number },
  roots: number[],
): number[] | null {
  if (!fit.impurities || fit.impurities.length < fit.nodeCount) return null;
  const useW = !!fit.nodeWeights && fit.nodeWeights.length >= fit.nodeCount;
  const nodes = alloc(ex, Math.max(fit.nodes.length, 1) * 8);
  writeTreeNodes(ex, nodes, fit.nodes, 4);
  const imp = f64s(ex, fit.impurities);
  const r = alloc(ex, Math.max(1, roots.length) * 4);
  writeI32(ex, r, roots);
  const out = alloc(ex, fit.nFeatures * 8);
  ex.treeImportancesSetNodeWeights(useW ? f64s(ex, fit.nodeWeights!) : 0);
  let rc: number;
  try {
    rc = ex.treeImportances(nodes, imp, fit.nodeCount, r, roots.length, fit.nFeatures, alloc(ex, fit.nFeatures * 8 + fit.nodeCount * 4 + 16), out);
  } finally {
    ex.treeImportancesSetNodeWeights(0);
  }
  if (rc !== 0) throw new IntrospectError(rc, "treeImportances");
  return Array.from(readF64(ex, out, fit.nFeatures));
}

export function vecExp(ex: EngineExports, x: number[]): number[] {
  const out = alloc(ex, Math.max(1, x.length) * 8);
  const rc = ex.vecExp(f64s(ex, x), x.length, out);
  if (rc !== 0) throw new IntrospectError(rc, "vecExp");
  return Array.from(readF64(ex, out, x.length));
}

export function informationCriteria(ex: EngineExports, meanLogLik: number, n: number, k: number): { aic: number; bic: number } {
  const out = alloc(ex, 16);
  const rc = ex.informationCriteria(meanLogLik, n, k, out);
  if (rc !== 0) throw new IntrospectError(rc, "informationCriteria");
  const r = readF64(ex, out, 2);
  return { aic: r[0]!, bic: r[1]! };
}
