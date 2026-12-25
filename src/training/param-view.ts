/**
 * F-49 Basic vs Full parameter view.
 * Basic: algorithm identity, seed where applicable, and constructor-like
 * arguments that affect fit or predict. Display-only (e.g. verbose) stay Full-only.
 * Switching views never changes values.
 */

export type ParamViewMode = "basic" | "full";

/** Train-page field ids shown in Basic view for the active algorithm. */
export function basicTrainFields(algorithmId: string): Set<string> {
  const common = new Set<string>(["algorithmId", "featureNames", "targetName"]);
  switch (algorithmId) {
    case "mlp":
      // Only fields the Train HTML actually renders (no dead Basic entries).
      return new Set([
        ...common,
        "mlpTask",
        "epochs",
        "learningRate",
        "dropout",
        "earlyStopping",
        "patience",
        "validationFraction",
      ]);
    case "ridge":
    case "lasso":
    case "elastic_net":
    case "linear_regression":
      return new Set([...common, "fitIntercept", "alpha", "seed"]);
    case "logistic_regression":
      return new Set([...common, "fitIntercept", "C", "seed"]);
    case "svc":
      return new Set([
        ...common,
        "kernel",
        "C",
        "gamma",
        "degree",
        "coef0",
        "shrinking",
        "tol",
        "svcProbability",
        "fitIntercept",
        "seed",
      ]);
    case "svr":
      return new Set([
        ...common,
        "kernel",
        "C",
        "epsilon",
        "gamma",
        "degree",
        "coef0",
        "shrinking",
        "tol",
        "fitIntercept",
        "seed",
      ]);
    case "kmeans":
    case "gmm":
    case "pca":
      return new Set([...common, "nClusters", "seed"]);
    default:
      return new Set([
        ...common,
        "fitIntercept",
        "alpha",
        "C",
        "epochs",
        "learningRate",
        "nClusters",
        "mlpTask",
        "seed",
      ]);
  }
}

/** Full-only display fields (affect presentation, not fit) — omitted from Basic. */
export const FULL_ONLY_DISPLAY_FIELDS = new Set<string>([
  "verbose",
  "paramView",
]);

export function isFieldVisible(
  algorithmId: string,
  field: string,
  mode: ParamViewMode,
): boolean {
  if (FULL_ONLY_DISPLAY_FIELDS.has(field) && field !== "paramView") {
    return mode === "full";
  }
  if (mode === "full") return true;
  return basicTrainFields(algorithmId).has(field);
}
