/**
 * Model introspection kernels (engines plan 6.1): impurity importances of
 * trees / forests, element-wise exp (odds ratios), information criteria.
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE } from "./kernels";
import { CART_NODE_STRIDE } from "./cart";

function nFeat(nodes: usize, i: i32): i32 {
  return load<i32>(nodes + usize(i * CART_NODE_STRIDE));
}
function nLeft(nodes: usize, i: i32): i32 {
  return load<i32>(nodes + usize(i * CART_NODE_STRIDE) + 4);
}
function nRight(nodes: usize, i: i32): i32 {
  return load<i32>(nodes + usize(i * CART_NODE_STRIDE) + 8);
}
let gImpNodeW: usize = 0;
function nCount(nodes: usize, i: i32): f64 {
  if (gImpNodeW != 0) return f64Load(gImpNodeW, i);
  return f64(load<i32>(nodes + usize(i * CART_NODE_STRIDE) + 12));
}

/** Weighted node sizes for the next treeImportances call (0 = sample counts). */
export function treeImportancesSetNodeWeights(w: usize): void {
  gImpNodeW = w;
}

/**
 * Mean decrease in impurity (sklearn feature_importances_): per tree,
 * Σ over split nodes of N_t·imp_t − N_l·imp_l − N_r·imp_r by feature,
 * normalized to sum 1; the forest averages the trees that have a split, then
 * normalizes again. Node weights are sample counts (bootstrap duplicates count).
 * scratch: nFeatures f64 + nodeCount i32 (stack). out: nFeatures.
 */
export function treeImportances(
  nodes: usize,
  impurities: usize,
  nodeCount: i32,
  roots: usize,
  nRoots: i32,
  nFeatures: i32,
  scratch: usize,
  out: usize,
): i32 {
  if (nFeatures < 1 || nRoots < 1 || nodeCount < 1) return ERR_SHAPE;
  const acc = scratch;
  const stack = scratch + usize(nFeatures) * 8;
  for (let j = 0; j < nFeatures; j++) f64Store(out, j, 0);
  let used = 0;
  for (let t = 0; t < nRoots; t++) {
    const root = i32Load(roots, t);
    if (root < 0 || root >= nodeCount) return ERR_SHAPE;
    for (let j = 0; j < nFeatures; j++) f64Store(acc, j, 0);
    let sp = 0;
    i32Store(stack, sp++, root);
    while (sp > 0) {
      const i = i32Load(stack, --sp);
      const f = nFeat(nodes, i);
      if (f < 0) continue;
      const l = nLeft(nodes, i);
      const r = nRight(nodes, i);
      if (f >= nFeatures || l < 0 || r < 0 || l >= nodeCount || r >= nodeCount) return ERR_SHAPE;
      const dec =
        nCount(nodes, i) * f64Load(impurities, i) -
        nCount(nodes, l) * f64Load(impurities, l) -
        nCount(nodes, r) * f64Load(impurities, r);
      f64Store(acc, f, f64Load(acc, f) + dec);
      if (sp + 2 > nodeCount) return ERR_SHAPE;
      i32Store(stack, sp++, l);
      i32Store(stack, sp++, r);
    }
    let s: f64 = 0;
    for (let j = 0; j < nFeatures; j++) s += f64Load(acc, j);
    if (nFeat(nodes, root) < 0) continue; // single-leaf tree: excluded (sklearn)
    used++;
    if (s > 0) for (let j = 0; j < nFeatures; j++) f64Store(out, j, f64Load(out, j) + f64Load(acc, j) / s);
  }
  if (used == 0) return OK;
  let s: f64 = 0;
  for (let j = 0; j < nFeatures; j++) s += f64Load(out, j);
  if (s > 0) for (let j = 0; j < nFeatures; j++) f64Store(out, j, f64Load(out, j) / s);
  return OK;
}

/** out[i] = exp(x[i]). */
export function vecExp(x: usize, n: i32, out: usize): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) f64Store(out, i, Math.exp(f64Load(x, i)));
  return OK;
}

/**
 * From a mean per-sample log-likelihood ll over n rows and k free parameters:
 * out[0] = AIC = −2·n·ll + 2k, out[1] = BIC = −2·n·ll + k·ln n.
 */
export function informationCriteria(ll: f64, n: i32, k: i32, out: usize): i32 {
  if (n < 1 || k < 0) return ERR_SHAPE;
  const nll = -2.0 * f64(n) * ll;
  f64Store(out, 0, nll + 2.0 * f64(k));
  f64Store(out, 1, nll + f64(k) * Math.log(f64(n)));
  return OK;
}
