/**
 * F-25 offer table — only proven format×algorithm pairs are offered.
 */

import type { ForeignAlgorithmId, ForeignFormat, ForeignOffer } from "./types";

/** Formats proven for classical linear-form regressors in this environment. */
export const PROVEN_LINEAR_FORMATS: ForeignFormat[] = [
  "onnx",
  "skops",
  "joblib",
];

export const PROVEN_LINEAR_ALGORITHMS: ForeignAlgorithmId[] = [
  "linear_regression",
  "ridge",
  "lasso",
  "elastic_net",
];

const DEFER: Array<{
  format: ForeignFormat;
  algorithmId: string;
  reason: string;
}> = [
  {
    format: "pytorch_state_dict",
    algorithmId: "linear_regression",
    reason:
      "PyTorch .pt/.pth is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "keras",
    algorithmId: "linear_regression",
    reason:
      "Keras .keras/.weights.h5 is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "pytorch_state_dict",
    algorithmId: "ridge",
    reason:
      "PyTorch .pt/.pth is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "keras",
    algorithmId: "ridge",
    reason:
      "Keras .keras/.weights.h5 is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "pytorch_state_dict",
    algorithmId: "lasso",
    reason:
      "PyTorch .pt/.pth is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "keras",
    algorithmId: "lasso",
    reason:
      "Keras .keras/.weights.h5 is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "pytorch_state_dict",
    algorithmId: "elastic_net",
    reason:
      "PyTorch .pt/.pth is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "keras",
    algorithmId: "elastic_net",
    reason:
      "Keras .keras/.weights.h5 is offered for MLP after parity, not for classical linear models (F-25 mismatch rule).",
  },
  {
    format: "onnx",
    algorithmId: "mlp",
    reason: "MLP ONNX mapping not proven in this slice.",
  },
  {
    format: "skops",
    algorithmId: "mlp",
    reason: "MLP is not a sklearn estimator; skops export deferred.",
  },
  {
    format: "joblib",
    algorithmId: "mlp",
    reason: "MLP is not a sklearn estimator; joblib export deferred.",
  },
  {
    format: "pytorch_state_dict",
    algorithmId: "mlp",
    reason:
      "PyTorch not installed / MLP state_dict export not proven in this environment.",
  },
  {
    format: "keras",
    algorithmId: "mlp",
    reason: "Keras/TF not available in this environment — deferred.",
  },
  {
    format: "onnx",
    algorithmId: "logistic_regression",
    reason: "Logistic foreign ONNX not proven in this slice.",
  },
  {
    format: "skops",
    algorithmId: "logistic_regression",
    reason: "Logistic skops inject/reload not proven in this slice.",
  },
  {
    format: "joblib",
    algorithmId: "logistic_regression",
    reason: "Logistic joblib inject/reload not proven in this slice.",
  },
];

export function listForeignOffers(
  algorithmId: string,
): ForeignOffer[] {
  const offers: ForeignOffer[] = [];
  if ((PROVEN_LINEAR_ALGORITHMS as string[]).includes(algorithmId)) {
    for (const format of PROVEN_LINEAR_FORMATS) {
      offers.push({
        format,
        algorithmId: algorithmId as ForeignAlgorithmId,
        offered: true,
      });
    }
  }
  for (const d of DEFER) {
    if (d.algorithmId === algorithmId) {
      offers.push({
        format: d.format,
        algorithmId: d.algorithmId,
        offered: false,
        deferReason: d.reason,
      });
    }
  }
  return offers;
}

export function isForeignExportOffered(
  algorithmId: string,
  format: ForeignFormat,
): boolean {
  return listForeignOffers(algorithmId).some(
    (o) => o.format === format && o.offered,
  );
}
