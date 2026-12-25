/**
 * F-48 hyperparameter search sampling on STREAM_SEARCH.
 * Uniform and log-uniform draws; list index via bounded PRNG.
 * Host Math.random is forbidden — no JS numerical fallback.
 */

import { f64Store, i32Store } from "./memory";
import { OK, ERR_DOMAIN, ERR_EMPTY } from "./kernels";
import {
  prngUseStream,
  prngNextF64,
  prngNextBounded,
  prngIsSeeded,
  STREAM_SEARCH,
} from "./prng";

/**
 * Continue the search stream where the previous draw left it. (It was restarted on every draw,
 * so every candidate of a random search with a continuous dimension was the same point.)
 */
function requireSearchStream(): i32 {
  if (prngIsSeeded() == 0) return ERR_DOMAIN;
  return prngUseStream(STREAM_SEARCH);
}

/** Uniform continuous sample on [low, high). Requires high > low. */
export function searchSampleUniform(
  low: f64,
  high: f64,
  outValue: usize,
): i32 {
  if (!isFinite(low) || !isFinite(high) || !(high > low)) return ERR_DOMAIN;
  const rc = requireSearchStream();
  if (rc != OK) return rc;
  f64Store(outValue, 0, low + (high - low) * prngNextF64());
  return OK;
}

/**
 * Log-uniform continuous sample on [low, high).
 * Requires low > 0 and high > low.
 */
export function searchSampleLogUniform(
  low: f64,
  high: f64,
  outValue: usize,
): i32 {
  if (!isFinite(low) || !isFinite(high) || !(low > 0.0) || !(high > low)) {
    return ERR_DOMAIN;
  }
  const rc = requireSearchStream();
  if (rc != OK) return rc;
  const logLo = Math.log(low);
  const logHi = Math.log(high);
  f64Store(outValue, 0, Math.exp(logLo + (logHi - logLo) * prngNextF64()));
  return OK;
}

/** Uniform index in [0, n). */
export function searchSampleListIndex(n: i32, outIndex: usize): i32 {
  if (n < 1) return ERR_EMPTY;
  const rc = requireSearchStream();
  if (rc != OK) return rc;
  i32Store(outIndex, 0, i32(prngNextBounded(u64(n))));
  return OK;
}

/** No-op export so the module is never empty under tree-shake edge cases. */
export function searchFactoryIterations(): i32 {
  return 10; // F-48 factory n_iter
}
