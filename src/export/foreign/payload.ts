/**
 * Build a linear-form foreign payload (OLS / Ridge / Lasso / ElasticNet)
 * from a native .spinoml bundle or fit state.
 */

import type { SpinomlModelFile } from "../../models/bundle";
import type { ForeignAlgorithmId, LinearForeignPayload } from "./types";
import { PROVEN_LINEAR_ALGORITHMS } from "./catalog";

export class ForeignExportError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ForeignExportError";
  }
}

function asNumArr(v: unknown): number[] | null {
  if (!Array.isArray(v)) return null;
  return v.map(Number);
}

/** Unwrap linear-form algorithm state (OLS / Ridge / Lasso / EN). */
export function extractLinearState(
  file: SpinomlModelFile,
): {
  algorithmId: ForeignAlgorithmId;
  coef: number[];
  intercept: number;
  fitIntercept: boolean;
  alpha: number;
  l1Ratio?: number;
} {
  const algo = file.manifest.algorithmId;
  if (!(PROVEN_LINEAR_ALGORITHMS as string[]).includes(algo)) {
    throw new ForeignExportError(
      `Foreign export for "${algo}" is not offered (proven: ${PROVEN_LINEAR_ALGORITHMS.join(", ")}).`,
    );
  }
  const st = file.algorithmState as unknown as Record<string, unknown>;
  let payload: Record<string, unknown> = st;
  if (st.kind === "generic") {
    payload = (st.payload as Record<string, unknown>) ?? {};
  } else if (st.kind === "registry") {
    // Model file v2 (algorithm registry): the fitted state, with the settings it was trained with.
    const params = ((file as unknown as { details?: { params?: Record<string, unknown> } }).details?.params) ?? {};
    payload = { ...params, ...((st.state as Record<string, unknown>) ?? {}) };
  }
  const coef = asNumArr(payload.coef);
  if (!coef || coef.length < 1) {
    throw new ForeignExportError("Missing linear coefficients in model state");
  }
  const intercept = Number(payload.intercept ?? 0);
  const fitIntercept = Boolean(payload.fitIntercept ?? true);
  let alpha = 0;
  if (algo === "linear_regression") {
    alpha = Number(payload.alpha ?? 0);
  } else {
    alpha = Number(payload.alpha ?? 1.0);
  }
  const out: {
    algorithmId: ForeignAlgorithmId;
    coef: number[];
    intercept: number;
    fitIntercept: boolean;
    alpha: number;
    l1Ratio?: number;
  } = {
    algorithmId: algo as ForeignAlgorithmId,
    coef,
    intercept,
    fitIntercept,
    alpha,
  };
  if (algo === "elastic_net") {
    out.l1Ratio = Number(payload.l1Ratio ?? 0.5);
  }
  return out;
}

export function buildLinearForeignPayload(
  file: SpinomlModelFile,
  options: {
    parityX?: number[];
    referencePredictions?: number[];
  } = {},
): LinearForeignPayload {
  const lin = extractLinearState(file);
  if (file.featureNames.length !== lin.coef.length) {
    throw new ForeignExportError(
      `featureNames length ${file.featureNames.length} ≠ coef length ${lin.coef.length}`,
    );
  }
  const payload: LinearForeignPayload = {
    kind: "spinoml-foreign-linear",
    version: "1.0.0",
    algorithmId: lin.algorithmId,
    featureNames: [...file.featureNames],
    targetName: file.targetName,
    coef: [...lin.coef],
    intercept: lin.intercept,
    fitIntercept: lin.fitIntercept,
    alpha: lin.alpha,
  };
  if (lin.l1Ratio != null) payload.l1Ratio = lin.l1Ratio;
  if (options.parityX) payload.parityX = [...options.parityX];
  if (options.referencePredictions) {
    payload.referencePredictions = [...options.referencePredictions];
  }
  return payload;
}
