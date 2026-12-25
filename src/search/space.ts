/**
 * F-48 search space expansion and sampling.
 * Grid: Cartesian product of list distributions only (factory empty until user adds).
 * Random: list / uniform / log-uniform via STREAM_SEARCH Wasm draws.
 */

import type { EngineExports } from "../engine/types";
import {
  sampleListIndex,
  sampleLogUniform,
  sampleUniform,
  factorySearchIterations,
} from "../engine/search-sample-api";
import type { AdapterOptions } from "../training/adapters";
import type {
  ParamDistribution,
  SearchableParam,
  SearchSpace,
  SearchStrategy,
} from "./types";

export const FACTORY_SEARCH_ITERATIONS = 10;

export const SEARCHABLE_PARAMS: SearchableParam[] = [
  "alpha",
  "l1Ratio",
  "C",
  "learningRate",
  "epochs",
  "batchSize",
  "nClusters",
  "nComponents",
  "fitIntercept",
];

export class SearchSpaceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SearchSpaceError";
  }
}

function assertList(dist: ParamDistribution, name: string): asserts dist is {
  kind: "list";
  values: Array<number | boolean>;
} {
  if (dist.kind !== "list") {
    throw new SearchSpaceError(
      `Grid search only accepts explicit lists for "${name}" (F-48). Continuous uniform/log-uniform on grid is deferred — discretization is not locked.`,
    );
  }
  if (dist.values.length < 1) {
    throw new SearchSpaceError(`List for "${name}" is empty`);
  }
}

/** Params present in space, stable alphabetical order for deterministic cartesian. */
export function orderedParamNames(space: SearchSpace): SearchableParam[] {
  return SEARCHABLE_PARAMS.filter((p) => space[p] != null);
}

export function validateSpace(
  strategy: SearchStrategy,
  space: SearchSpace,
): void {
  const names = orderedParamNames(space);
  if (strategy === "grid" && names.length === 0) {
    throw new SearchSpaceError(
      "Factory grid is empty until the user adds values (F-48).",
    );
  }
  for (const name of names) {
    const dist = space[name]!;
    if (strategy === "grid") {
      assertList(dist, name);
    } else if (dist.kind === "list") {
      if (dist.values.length < 1) {
        throw new SearchSpaceError(`List for "${name}" is empty`);
      }
    } else if (dist.kind === "uniform") {
      if (!(dist.high > dist.low) || !Number.isFinite(dist.low) || !Number.isFinite(dist.high)) {
        throw new SearchSpaceError(
          `uniform "${name}" requires finite high > low`,
        );
      }
    } else if (dist.kind === "log_uniform") {
      if (
        !(dist.low > 0) ||
        !(dist.high > dist.low) ||
        !Number.isFinite(dist.low) ||
        !Number.isFinite(dist.high)
      ) {
        throw new SearchSpaceError(
          `log_uniform "${name}" requires finite high > low > 0`,
        );
      }
    }
  }
}

function assignParam(
  params: AdapterOptions,
  name: SearchableParam,
  value: number | boolean,
): void {
  switch (name) {
    case "alpha":
      params.alpha = Number(value);
      break;
    case "l1Ratio":
      params.l1Ratio = Number(value);
      break;
    case "C":
      params.C = Number(value);
      break;
    case "learningRate":
      params.learningRate = Number(value);
      break;
    case "epochs":
      params.epochs = Math.max(1, Math.trunc(Number(value)));
      break;
    case "batchSize":
      params.batchSize = Math.max(1, Math.trunc(Number(value)));
      break;
    case "nClusters":
      params.nClusters = Math.max(1, Math.trunc(Number(value)));
      break;
    case "nComponents":
      params.nComponents = Math.max(1, Math.trunc(Number(value)));
      break;
    case "fitIntercept":
      params.fitIntercept = Boolean(value);
      break;
    default: {
      const _exhaustive: never = name;
      void _exhaustive;
    }
  }
}

/** Cartesian product of list values in alphabetical param order. */
export function expandGrid(space: SearchSpace): AdapterOptions[] {
  validateSpace("grid", space);
  const names = orderedParamNames(space);
  let combos: AdapterOptions[] = [{}];
  for (const name of names) {
    const dist = space[name]!;
    assertList(dist, name);
    const next: AdapterOptions[] = [];
    for (const base of combos) {
      for (const v of dist.values) {
        const row: AdapterOptions = { ...base };
        assignParam(row, name, v);
        next.push(row);
      }
    }
    combos = next;
  }
  return combos;
}

function sampleOne(
  exports: EngineExports,
  name: SearchableParam,
  dist: ParamDistribution,
): number | boolean {
  if (dist.kind === "list") {
    const i = sampleListIndex(exports, dist.values.length);
    return dist.values[i]!;
  }
  if (dist.kind === "uniform") {
    return sampleUniform(exports, dist.low, dist.high);
  }
  return sampleLogUniform(exports, dist.low, dist.high);
}

/** Draw one random configuration (STREAM_SEARCH inside Wasm). */
export function sampleRandomParams(
  exports: EngineExports,
  space: SearchSpace,
): AdapterOptions {
  validateSpace("random", space);
  const names = orderedParamNames(space);
  if (names.length === 0) {
    throw new SearchSpaceError(
      "Randomized search space is empty — declare at least one distribution (F-48).",
    );
  }
  const params: AdapterOptions = {};
  for (const name of names) {
    assignParam(params, name, sampleOne(exports, name, space[name]!));
  }
  return params;
}

export function resolveNIter(
  exports: EngineExports,
  nIter: number | undefined,
): number {
  const factory = factorySearchIterations(exports);
  const n = nIter ?? factory;
  if (!(n >= 1) || !Number.isInteger(n)) {
    throw new SearchSpaceError("nIter must be an integer >= 1");
  }
  // Keep host constant aligned with Wasm factory export
  if (factory !== FACTORY_SEARCH_ITERATIONS) {
    throw new SearchSpaceError(
      `Wasm factory search iterations ${factory} ≠ host ${FACTORY_SEARCH_ITERATIONS}`,
    );
  }
  return n;
}

export function mergeOptions(
  base: AdapterOptions | undefined,
  trial: AdapterOptions,
  seed: bigint,
): AdapterOptions {
  return {
    ...(base ?? {}),
    ...trial,
    seed,
  };
}
