/**
 * Model lifecycle interface without fake algorithms.
 * Concrete estimators register only when their math is implemented and tested.
 */

export type ModelStatus =
  | "unconfigured"
  | "configured"
  | "fitting"
  | "fitted"
  | "failed"
  | "cancelled";

export interface ModelSchema {
  featureNames: string[];
  featureTypes: string[];
  targetName?: string;
  targetType?: string;
  classLabels?: string[];
}

export interface ModelBundleManifest {
  modelFormatVersion: "1.0.0" | "2.0.0";
  algorithmId: string;
  algorithmVersion: string;
  implementationVersion: string;
  engineId: string;
  seed: string; // unsigned 64-bit decimal
  schema: ModelSchema;
  status: ModelStatus;
  /** SHA-256 of parameter payload; required on persist (F-25). */
  payloadDigest?: string;
}

/**
 * The algorithm registry (src/models/registry.ts) is the single list of
 * implemented algorithms; these helpers read it (baselines excluded).
 */
import "./specs";
import { getAlgorithm, listAlgorithms, type AlgorithmSpec } from "./registry";

export function listRegisteredAlgorithms(): string[] {
  return listAlgorithms().map((s) => s.id).sort();
}

/** The spec of an implemented algorithm; throws for anything else (no fake estimators). */
export function createEstimator(algorithmId: string): AlgorithmSpec {
  return getAlgorithm(algorithmId);
}
