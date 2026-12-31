/**
 * scikit-learn's names for the parameters of the models. By default a parameter has scikit-learn's
 * name in camelCase (`n_estimators` → `nEstimators`); the table below holds the others.
 */
import { getAlgorithm } from "../../../src/models/registry";
import "../../../src/models/specs";

/** Another name in scikit-learn (Markdown), or null: scikit-learn's class has no such parameter. */
const OTHER: Record<string, Record<string, string | null>> = {
  "*": { seed: "`random_state`", maxFeaturesValue: "`max_features`, as a number" },
  linear_regression: { inference: null, confidenceLevel: null },
  ridge: { alphaSelection: "the class `RidgeCV`", alphas: "`alphas` of `RidgeCV`" },
  lasso: { alphaSelection: "the class `LassoCV`", nAlphas: "`n_alphas` of `LassoCV`", eps: "`eps` of `LassoCV`", cvFolds: "`cv` of `LassoCV`" },
  logistic_regression: { threshold: null, maxIterProx: "`max_iter`, for the solvers of the L1 and elastic net penalties", confidenceLevel: null },
  random_forest_regressor: { splitter: null },
  random_forest_classifier: { splitter: null },
  calibrated: { baseAlgorithm: "`estimator`", baseParams: "the parameters of `estimator`", cvFolds: "`cv`" },
};

const snake = (camel: string) => camel.replace(/(?!^)[A-Z]/g, (c) => `_${c.toLowerCase()}`);
/** scikit-learn's own capital letters, lost in snake_case. */
const CAPITALS: Record<string, string> = { c: "C" };

/** The scikit-learn class an algorithm matches (null: another library's). */
export function sklearnClass(algorithmId: string): string | null {
  return /sklearn[\w.]*\.[A-Z]\w+/.exec(getAlgorithm(algorithmId).doc.reference ?? "")?.[0] ?? null;
}

/** scikit-learn's name for a model's parameter, in Markdown (null: it has none). */
export function sklearnName(algorithmId: string, param: string): string | null {
  if (!sklearnClass(algorithmId)) return null;
  for (const table of [OTHER[algorithmId], OTHER["*"]]) if (table && param in table) return table[param]!;
  const name = snake(param);
  return `\`${CAPITALS[name] ?? name}\``;
}

/** The exceptions (checked by a test: every one names a parameter that exists). */
export const SKLEARN_EXCEPTIONS = OTHER;
