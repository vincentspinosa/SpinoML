/**
 * The model file: JSON, with the trained state, every parameter, the preprocessing and the protocol.
 * Pickle and foreign formats are refused on load. Prediction never refits.
 */

export const MODEL_FORMAT_VERSION = "1.0.0" as const;

/** The trained state of one algorithm. */
export interface TrainedState {
  algorithmId: string;
  algorithmVersion: number;
  state: Record<string, unknown>;
}

export interface SpinomlModelFile {
  format: "spinoml-model";
  formatVersion: typeof MODEL_FORMAT_VERSION;
  /** SHA-256 hex of the canonical JSON of algorithmState and details (UTF-8). */
  payloadDigest: string;
  algorithmState: TrainedState;
  featureNames: string[];
  targetName: string;
  details: ModelDetails;
}

export interface ModelDetails {
  /** The version of SpinoML that trained it. */
  spinomlVersion: string;
  engineId: string;
  createdAt: string;
  task: string;
  /** Every parameter, defaults included. */
  params: Record<string, unknown>;
  protocol: Record<string, unknown>;
  seed: string;
  datasetFingerprint: string;
  /** Raw input columns expected (from the fitted pipeline, or the features). */
  inputSchema: Array<{ name: string; type: string; categories?: string[]; unit?: string; offsets?: Array<number | null> }>;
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
  /** Training inputs profile (ranges, Mahalanobis reference): extrapolation flags. */
  trainingProfile?: Record<string, unknown> | null;
  /** How the training file was read, when it is not the usual way: a new file is read the same. */
  reading?: Record<string, unknown>;
  /** The training data were prepared in a way that this file does not hold (why): new rows must come prepared alike. */
  prepared?: string;
  /** Then: the run whose steps learned values (data of another run have other values). */
  preparedRun?: string;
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
      "Pickle-based model files are refused. Use a file written by model.save.",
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
      "Foreign research exports cannot be reopened in SpinoML. Use a file written by model.save.",
    );
  }
}

/** What the digest covers: the state and the details, as JSON with sorted keys (nested). */
export function digestText(file: Pick<SpinomlModelFile, "algorithmState" | "details">): string {
  return stableStringify({ algorithmState: file.algorithmState, details: file.details });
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
    throw new Error("Web Crypto subtle.digest unavailable for SHA-256");
  }
  const dig = await subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(dig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function parseModelFile(
  text: string,
  fileName = "model.json",
): Promise<SpinomlModelFile> {
  assertNoPickleName(fileName);
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error("this is not JSON");
  }
  if (!parsed || typeof parsed !== "object") {
    throw new Error("this is not a SpinoML model");
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.format !== "spinoml-model") {
    throw new Error("this is not a SpinoML model (a file written by model.save, or the object given by model.toJSON)");
  }
  const file = obj as unknown as SpinomlModelFile;
  if (!file.formatVersion || !file.algorithmState || !file.payloadDigest || !file.details) {
    throw new Error("a part of the model is missing");
  }
  if (obj.formatVersion !== MODEL_FORMAT_VERSION) {
    throw new Error(`unsupported model file version ${String(obj.formatVersion)} (SpinoML reads ${MODEL_FORMAT_VERSION})`);
  }
  const expected = await sha256Hex(digestText(file));
  if (expected !== file.payloadDigest) {
    throw new Error("the model was changed or damaged after it was saved, so its predictions can't be trusted. Save it again from the training");
  }
  return file;
}

