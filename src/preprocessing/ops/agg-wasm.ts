/**
 * Aggregation helpers — all reductions run in Wasm (no JS numerical fallback).
 */

import type { EngineExports } from "../../engine/types";
import { neumaierSum, variance, quantileType7 } from "../../engine/api";
import { alloc, readF64, writeF64, readI32 } from "../../engine/memory";
import { fitImputeStat } from "../../engine/preprocess-api";

export function apiSum(exports: EngineExports, finite: number[]): number {
  if (finite.length === 0) {
    throw new Error("sum of empty finite set is undefined");
  }
  return neumaierSum(exports, finite);
}

export function apiMean(exports: EngineExports, finite: number[]): number {
  if (finite.length === 0) {
    throw new Error("mean of empty finite set is undefined");
  }
  return neumaierSum(exports, finite) / finite.length;
}

export function apiMedian(exports: EngineExports, finite: number[]): number {
  if (finite.length === 0) {
    throw new Error("median of empty finite set is undefined");
  }
  return fitImputeStat(
    exports,
    finite,
    finite.map(() => true),
    "median",
  );
}

export function apiSampleStd(exports: EngineExports, finite: number[]): number {
  if (finite.length < 2) {
    throw new Error("sample std requires at least 2 finite values");
  }
  const v = variance(exports, finite, 1);
  // Single IEEE sqrt of a Wasm-computed variance.
  return Math.sqrt(v);
}

/** Sort finite values in Wasm via argsort, then type-7 quantile at p. */
export function sortedQuantile(
  exports: EngineExports,
  finite: number[],
  p: number,
): number {
  const n = finite.length;
  const ptr = alloc(exports, n * 8);
  const idxPtr = alloc(exports, n * 4);
  writeF64(exports, ptr, finite);
  const rc = exports.argsort(ptr, n, idxPtr);
  if (rc !== 0) throw new Error(`argsort failed: ${rc}`);
  const order = readI32(exports, idxPtr, n);
  const sorted = Array.from(order, (i) => finite[i]!);
  return quantileType7(exports, sorted, p);
}

export function apiMin(exports: EngineExports, finite: number[]): number {
  if (finite.length === 0) {
    throw new Error("min of empty finite set is undefined");
  }
  return sortedQuantile(exports, finite, 0);
}

export function apiMax(exports: EngineExports, finite: number[]): number {
  if (finite.length === 0) {
    throw new Error("max of empty finite set is undefined");
  }
  return sortedQuantile(exports, finite, 1);
}

export function apiSampleVar(exports: EngineExports, finite: number[]): number {
  const sd = apiSampleStd(exports, finite);
  return sd * sd;
}
