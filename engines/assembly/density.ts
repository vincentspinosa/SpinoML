/** Histograms of the charts: bins of equal width. */

import { f64Load, f64Store, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, } from "./kernels";

/**
 * numpy.histogram(values, bins=nBins) semantics: nBins equal-width bins over
 * [min, max]; every bin half-open [e_i, e_{i+1}) except the last, closed.
 * A constant sample uses the range [v − 0.5, v + 0.5] (numpy). Non-finite
 * values must be filtered by the host. outEdges: nBins + 1; outCounts: nBins (i32).
 */
export function densityHistogram(
  values: usize,
  n: i32,
  nBins: i32,
  outEdges: usize,
  outCounts: usize,
): i32 {
  if (n < 0 || nBins < 1) return ERR_SHAPE;
  let lo: f64 = Infinity;
  let hi: f64 = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = f64Load(values, i);
    if (!isFinite(v)) return ERR_DOMAIN;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (n == 0) {
    lo = 0.0;
    hi = 1.0;
  } else if (lo == hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  const step = (hi - lo) / f64(nBins);
  for (let e = 0; e <= nBins; e++) f64Store(outEdges, e, lo + f64(e) * step);
  f64Store(outEdges, nBins, hi);
  for (let b = 0; b < nBins; b++) i32Store(outCounts, b, 0);
  const norm = f64(nBins) / (hi - lo);
  for (let i = 0; i < n; i++) {
    const v = f64Load(values, i);
    let b = i32(Math.floor((v - lo) * norm));
    if (b >= nBins) b = nBins - 1;
    if (b < 0) b = 0;
    // Correct rounding against the stored edges (numpy does the same).
    if (v < f64Load(outEdges, b) && b > 0) b--;
    else if (b + 1 < nBins && v >= f64Load(outEdges, b + 1)) b++;
    const p = outCounts + usize(b) * 4;
    store<i32>(p, load<i32>(p) + 1);
  }
  return OK;
}
