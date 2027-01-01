/**
 * Host wrappers for clustering and anomaly metrics.
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "./memory";
import {
  MetricUndefinedError,
  MetricKernelError,
} from "./metrics-api";

export { MetricUndefinedError, MetricKernelError };

function requireOk(code: number, label: string): void {
  if (code === -20) throw new MetricUndefinedError(label);
  if (code !== 0) throw new MetricKernelError(code, label);
}

function packLabels(exports: EngineExports, labels: number[]): number {
  const ptr = alloc(exports, labels.length * 4);
  writeI32(
    exports,
    ptr,
    labels.map((v) => Math.trunc(v)),
  );
  return ptr;
}

function clusterScratchBytes(n: number, nFeat: number, kGuess: number): number {
  return (
    n * 8 +
    kGuess * nFeat * 8 +
    kGuess * 16 +
    nFeat * 8 +
    64
  ) * 8;
}

export interface ClusterInternalResult {
  value: number;
  noiseExcluded: number;
}

export function silhouette(
  exports: EngineExports,
  X: number[],
  labels: number[],
  nFeat: number,
  noiseLabel = -1,
): ClusterInternalResult {
  const n = labels.length;
  if (X.length !== n * nFeat) throw new Error("X/labels shape mismatch");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const lab = packLabels(exports, labels);
  const scratch = alloc(exports, Math.max(clusterScratchBytes(n, nFeat, new Set(labels).size), 64));
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = exports.metricSilhouette(
    xPtr,
    lab,
    n,
    nFeat,
    noiseLabel,
    scratch,
    out,
    excl,
  );
  requireOk(rc, "silhouette");
  return { value: readF64(exports, out, 1)[0]!, noiseExcluded: readI32(exports, excl, 1)[0]! };
}

export function daviesBouldin(
  exports: EngineExports,
  X: number[],
  labels: number[],
  nFeat: number,
  noiseLabel = -1,
): ClusterInternalResult {
  const n = labels.length;
  if (X.length !== n * nFeat) throw new Error("X/labels shape mismatch");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const lab = packLabels(exports, labels);
  const scratch = alloc(exports, Math.max(clusterScratchBytes(n, nFeat, new Set(labels).size), 64));
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = exports.metricDaviesBouldin(
    xPtr,
    lab,
    n,
    nFeat,
    noiseLabel,
    scratch,
    out,
    excl,
  );
  requireOk(rc, "davies_bouldin");
  return { value: readF64(exports, out, 1)[0]!, noiseExcluded: readI32(exports, excl, 1)[0]! };
}

export function adjustedRandIndex(exports: EngineExports, labelsTrue: number[], labelsPred: number[]): number {
  if (labelsTrue.length !== labelsPred.length) throw new Error("length mismatch");
  const n = labelsTrue.length;
  const t = packLabels(exports, labelsTrue);
  const p = packLabels(exports, labelsPred);
  const scratch = alloc(exports, (4 * n + new Set(labelsTrue).size * new Set(labelsPred).size + 8) * 4);
  const out = alloc(exports, 8);
  requireOk(exports.metricAdjustedRand(t, p, n, scratch, out), "adjusted_rand");
  return readF64(exports, out, 1)[0]!;
}
