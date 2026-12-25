/**
 * Native SpinoML model bundle (F-25): JSON manifest + binary64 payloads.
 * Extension `.spinoml`. Pickle / foreign formats are refused on load.
 * Prediction never refits.
 */

import { ENGINE_ID } from "../engine/types";
import type { ModelBundleManifest } from "./lifecycle";

export const MODEL_FORMAT_VERSION = "1.0.0" as const;
/** Format with embedded preprocessing, full parameters and protocol (engines plan 6.4). */
export const MODEL_FORMAT_VERSION_2 = "2.0.0" as const;

export type BundleTask =
  | "regression"
  | "binary"
  | "multiclass";

export interface LinearBundleState {
  kind: "linear" | "ridge";
  coef: number[];
  intercept: number;
  rank: number;
  fitIntercept: boolean;
  alpha: number;
}

export interface LogisticBundleState {
  kind: "logistic";
  coef: number[];
  intercept: number[];
  nClasses: number;
  binary: boolean;
  C: number;
  fitIntercept: boolean;
}

export interface MlpBundleState {
  kind: "mlp";
  params: number[];
  widths: number[];
  nLayers: number;
  task: BundleTask;
  hiddenActivation: string;
  classes: number[] | null;
  finalLoss: number;
}

/** Full-catalogue adapter payload (SPI-14). */
export interface GenericBundleState {
  kind: "generic";
  algorithmId: string;
  payload: Record<string, unknown>;
}

export type AlgorithmState =
  | LinearBundleState
  | LogisticBundleState
  | MlpBundleState
  | GenericBundleState
  | RegistryBundleState;

/** v2 payload: the registry state of one algorithm. */
export interface RegistryBundleState {
  kind: "registry";
  algorithmId: string;
  algorithmVersion: number;
  state: Record<string, unknown>;
}

export interface SpinomlModelFile {
  kind: "spinoml-model";
  modelFormatVersion: typeof MODEL_FORMAT_VERSION | typeof MODEL_FORMAT_VERSION_2;
  manifest: ModelBundleManifest;
  /** SHA-256 hex of canonical algorithmState JSON (UTF-8). */
  payloadDigest: string;
  algorithmState: AlgorithmState;
  featureNames: string[];
  targetName: string;
  /** v2 only (covered by payloadDigest together with algorithmState). */
  details?: ModelDetailsV2;
}

export interface ModelDetailsV2 {
  appVersion: string;
  engineId: string;
  createdAt: string;
  task: string;
  /** Every parameter, defaults included. */
  params: Record<string, unknown>;
  protocol: Record<string, unknown>;
  seed: string;
  datasetFingerprint: string;
  /** Raw input columns expected (from the fitted pipeline, or the features). */
  inputSchema: Array<{ name: string; type: string; categories?: string[] }>;
  /** FittedPipeline JSON, or null when trained on the dataset as is. */
  fittedPipeline: Record<string, unknown> | null;
  /** Class id → label (classification). */
  labels: string[] | null;
  labelType: "number" | "string" | "boolean" | null;
  positiveClass: string | null;
  threshold: number | null;
  convergence: boolean | null;
  nTrainRows: number;
  metrics: Record<string, unknown>;
  timings: Record<string, number>;
  /** Training inputs profile (ranges, Mahalanobis reference): extrapolation flags (7.4). */
  trainingProfile?: Record<string, unknown> | null;
}

function assertNoPickleName(name: string): void {
  const lower = name.toLowerCase();
  if (
    lower.endsWith(".pkl") ||
    lower.endsWith(".pickle") ||
    lower.endsWith(".joblib") ||
    lower.includes("cloudpickle") ||
    lower.endsWith(".skops")
  ) {
    throw new Error(
      "Pickle-based model files are refused (F-25). Use a native .spinoml bundle.",
    );
  }
  if (
    lower.endsWith(".onnx") ||
    lower.endsWith(".pt") ||
    lower.endsWith(".pth") ||
    lower.endsWith(".keras") ||
    lower.endsWith(".h5") ||
    lower.endsWith(".weights.h5")
  ) {
    throw new Error(
      "Foreign research exports cannot be reopened in SpinoML (F-25). Use a native .spinoml bundle.",
    );
  }
}

/** Digest input: the state (v1), or the state and the v2 details together. */
export function digestText(file: Pick<SpinomlModelFile, "algorithmState" | "details" | "modelFormatVersion">): string {
  return file.modelFormatVersion === MODEL_FORMAT_VERSION_2
    ? stableStringify({ algorithmState: file.algorithmState, details: file.details })
    : canonicalStateJson(file.algorithmState);
}

/** Canonical JSON for digest with sorted object keys (nested). */
export function canonicalStateJson(state: AlgorithmState): string {
  return stableStringify(state);
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => stableStringify(v)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys
    .map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`)
    .join(",")}}`;
}

export async function sha256Hex(text: string): Promise<string> {
  const data = new TextEncoder().encode(text);
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new Error("Web Crypto subtle.digest unavailable for SHA-256 (F-25)");
  }
  const dig = await subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(dig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function buildModelFile(input: {
  algorithmId: string;
  algorithmVersion?: string;
  seed?: string;
  status?: ModelBundleManifest["status"];
  algorithmState: AlgorithmState;
  featureNames: string[];
  targetName: string;
  classLabels?: string[];
}): Promise<SpinomlModelFile> {
  const payloadDigest = await sha256Hex(
    canonicalStateJson(input.algorithmState),
  );
  const manifest: ModelBundleManifest = {
    modelFormatVersion: MODEL_FORMAT_VERSION,
    algorithmId: input.algorithmId,
    algorithmVersion: input.algorithmVersion ?? "1.0.0",
    implementationVersion: "1.0.0",
    engineId: ENGINE_ID,
    seed: input.seed ?? "0",
    schema: {
      featureNames: input.featureNames,
      featureTypes: input.featureNames.map(() => "Float"),
      targetName: input.targetName,
      targetType: "Float",
      ...(input.classLabels ? { classLabels: input.classLabels } : {}),
    },
    status: input.status ?? "fitted",
    payloadDigest,
  };
  return {
    kind: "spinoml-model",
    modelFormatVersion: MODEL_FORMAT_VERSION,
    manifest,
    payloadDigest,
    algorithmState: input.algorithmState,
    featureNames: input.featureNames,
    targetName: input.targetName,
  };
}

export function serializeModelFile(file: SpinomlModelFile): string {
  return `${JSON.stringify(file, null, 2)}\n`;
}

export async function parseModelFile(
  text: string,
  fileName = "model.spinoml",
): Promise<SpinomlModelFile> {
  assertNoPickleName(fileName);
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error("Invalid .spinoml JSON");
  }
  if (!parsed || typeof parsed !== "object") {
    throw new Error("Invalid .spinoml root");
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.kind !== "spinoml-model") {
    throw new Error('Not a native SpinoML model (kind must be "spinoml-model")');
  }
  if (obj.modelFormatVersion !== MODEL_FORMAT_VERSION && obj.modelFormatVersion !== MODEL_FORMAT_VERSION_2) {
    throw new Error(
      `Unsupported modelFormatVersion ${String(obj.modelFormatVersion)} (need ${MODEL_FORMAT_VERSION} or ${MODEL_FORMAT_VERSION_2})`,
    );
  }
  const file = obj as unknown as SpinomlModelFile;
  if (!file.manifest || !file.algorithmState || !file.payloadDigest) {
    throw new Error("Incomplete .spinoml bundle");
  }
  if (file.modelFormatVersion === MODEL_FORMAT_VERSION_2 && !file.details) {
    throw new Error("Incomplete .spinoml v2 bundle (details missing)");
  }
  const expected = await sha256Hex(digestText(file));
  if (expected !== file.payloadDigest) {
    throw new Error("payloadDigest mismatch — refusing tampered or corrupt bundle (F-25)");
  }
  if (
    file.manifest.payloadDigest &&
    file.manifest.payloadDigest !== file.payloadDigest
  ) {
    throw new Error("manifest.payloadDigest does not match payloadDigest");
  }
  return file;
}

