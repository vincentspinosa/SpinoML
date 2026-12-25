/**
 * F-25 foreign research export catalogue.
 * A format×algorithm pair is offered only after a real reload parity test.
 */

export type ForeignFormat =
  | "onnx"
  | "skops"
  | "joblib"
  | "pytorch_state_dict"
  | "keras";

/** Classical linear-form regressors with proven onnx/skops/joblib parity. */
export type ForeignAlgorithmId =
  | "linear_regression"
  | "ridge"
  | "lasso"
  | "elastic_net";

export interface LinearForeignPayload {
  kind: "spinoml-foreign-linear";
  version: "1.0.0";
  algorithmId: ForeignAlgorithmId;
  featureNames: string[];
  targetName: string;
  coef: number[];
  intercept: number;
  fitIntercept: boolean;
  /** Ridge/Lasso/EN alpha; 0 for OLS linear_regression. */
  alpha: number;
  /** ElasticNet l1_ratio; ignored for other algorithms (default 0.5 for EN). */
  l1Ratio?: number;
  /** Wasm reference predictions on the parity matrix (optional). */
  referencePredictions?: number[];
  /** Row-major parity design matrix (optional). */
  parityX?: number[];
}

export interface ForeignOffer {
  format: ForeignFormat;
  /** Algorithm id (may be non-linear when listing deferrals). */
  algorithmId: string;
  /** True only when reload parity is proven in this environment. */
  offered: boolean;
  deferReason?: string;
}

export interface ForeignExportResult {
  format: ForeignFormat;
  algorithmId: ForeignAlgorithmId;
  filename: string;
  /** File bytes (ONNX / skops / joblib). */
  bytes: Uint8Array;
  mimeType: string;
}
