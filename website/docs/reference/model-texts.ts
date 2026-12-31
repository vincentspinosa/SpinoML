/** What the registries do not say about each algorithm: when to choose it, and what `result.introspection` holds. */
import { field, values, type ApiItem } from "./model";

const COEF = field("coefficients", "Record<string, number>", "The coefficient of each column");
const INTERCEPT = field("intercept", "number", "The value predicted when every column is 0");
const IMPORTANCES = [
  field("importances", "Record<string, number>", "The importance of each column. They add up to 1"),
  field("importanceNote", "string", "How they are computed, and their limits"),
];
const TABLE = (kind: "t" | "z"): ApiItem[] => [
  field("terms", "string[]", "The names of the lines: `const` is the intercept, then the columns"),
  field("coef", "number[]", "The coefficients"),
  field("se", "number[]", "Their standard errors"),
  field(kind, "number[]", kind === "t" ? "Their t statistics" : "Their z statistics (Wald)"),
  field("pValues", "number[]", "Their p-values"),
  field("ciLow, ciHigh", "number[]", "Their confidence intervals"),
  field("confidenceLevel", "number", "The level of the intervals: 0.95 is 95 %"),
];

/** One line: when to choose the model. */
export const WHEN: Record<string, string> = {
  linear_regression: "To explain a quantity: each column gets a coefficient, with its p-value and its confidence interval.",
  ridge: "As a linear regression, when the columns are many or repeat each other: the penalty keeps the coefficients stable.",
  lasso: "As a linear regression, when many columns are useless: some coefficients become exactly 0.",
  logistic_regression: "The first model to try for classes: fast, with good probabilities and coefficients that can be explained.",
  random_forest_regressor: "Curves and combinations of columns, without scaling and with little to adjust.",
  random_forest_classifier: "Curves and combinations of columns, without scaling and with little to adjust.",
  gradient_boosting_regressor: "Often the most accurate on tables, once its settings are searched.",
  gradient_boosting_classifier: "Often the most accurate on tables, once its settings are searched.",
  mlp: "A neural network, for a number or a class: many rows, and columns on similar scales. It has the most settings.",
  kmeans: "To make a given number of groups of similar rows, without a target.",
  isolation_forest: "To find the unusual rows, without a target.",
  dummy_regressor: "A baseline: any model worth keeping does better.",
  dummy_classifier: "A baseline: any model worth keeping does better.",
  calibrated: "When the probabilities themselves matter (a risk, a price), and not only the class.",
};

export const INTROSPECTION: Record<string, ApiItem[]> = {
  linear_regression: [
    COEF,
    INTERCEPT,
    field("rank", "number", "How many columns bring something the others do not"),
    field("inferenceNote", "string | undefined", "Why there are no statistics"),
    field("inference", "object | undefined", "The statistics of the model, unless **inference** is false", {
      children: [
        ...TABLE("t"),
        field("seHC", "object", "Standard errors that stay right when the spread of the errors changes, in four versions", { children: [field("HC0, HC1, HC2, HC3", "number[]", "One value for each line. HC3 is the most careful")] }),
        field("sigma2", "number", "The variance of the errors"),
        field("r2, adjR2", "number", "R², and R² adjusted for the number of columns"),
        field("fStatistic, fPValue", "number", "The F test: do the columns explain anything?"),
        field("logLik, aic, bic", "number", "The log-likelihood, and the criteria AIC and BIC (smaller is better)"),
        field("conditionNumber", "number", "Above 30, some columns nearly repeat others"),
        field("dfResid, dfModel, nObs", "number", "The degrees of freedom, and the number of rows"),
      ],
    }),
  ],
  ridge: [
    COEF,
    INTERCEPT,
    field("rank", "number", "How many columns bring something the others do not"),
    field("alpha", "number", "The strength used: the best of **alphas** when it was searched"),
    field("effectiveDf", "number", "How many free coefficients the model is worth"),
    field("gcv, looMse", "number", "Two estimates of the error on new rows: generalized cross-validation, and leave-one-out"),
    field("alphaPath", "object[] | undefined", 'With `alphaSelection: "loo"`: each strength tried, and its error'),
  ],
  lasso: [
    COEF,
    INTERCEPT,
    field("nonZero", "number", "How many coefficients are not 0"),
    field("dualGap", "number", "How far the solution can be from the best one"),
    field("nIter", "number", "The passes over the columns"),
    field("converged", "boolean", "Whether it reached **tol** before **maxIter**"),
    field("alpha", "number", "The strength used"),
    field("alphaPath", "Array<{ alpha: number; cvMse: number }> | undefined", 'With `alphaSelection: "cv"`: each strength tried, and its error'),
  ],
  logistic_regression: [
    field("penalty", "string", "The penalty used"),
    field("coefficients", "Record<string, number> | Array<Record<string, number>>", "The coefficient of each column, on the log-odds. More than two classes: one object for each class"),
    field("intercept", "number | number[]", "The intercept. More than two classes: one for each class"),
    field("oddsRatios", "Record<string, number> | Array<Record<string, number>>", "By how much the odds are multiplied when the column goes up by 1"),
    field("nonZero", "number", "How many coefficients are not 0"),
    field("nIter", "number", "The iterations done"),
    field("converged", "boolean", "Whether it reached **tol** before the largest number of iterations"),
    field("inference", "object | undefined", 'Two classes and `penalty: "none"`: the statistics of the coefficients', { children: [...TABLE("z"), field("oddsRatioCiLow, oddsRatioCiHigh", "number[]", "The confidence intervals of the odds ratios")] }),
    field("inferenceNote", "string | undefined", "Why there are no statistics"),
    field("note", "string", "How to read the coefficients"),
  ],
  random_forest_regressor: [field("nEstimators", "number", "The number of trees"), field("oobScore", "number | null", "R² on the rows that each tree did not see, when **oobScore** is true"), ...IMPORTANCES],
  random_forest_classifier: [field("nEstimators", "number", "The number of trees"), field("oobScore", "number | null", "The accuracy on the rows that each tree did not see, when **oobScore** is true"), ...IMPORTANCES],
  gradient_boosting_regressor: [
    field("nEstimators", "number", "The number of trees asked for"),
    field("stagesKeptByEarlyStopping", "number | null", "The number of trees kept by the early stopping; null without it"),
    field("learningRate", "number", "The learning rate used"),
    field("init", "number", "The value before the first tree"),
    ...IMPORTANCES,
  ],
  gradient_boosting_classifier: [
    field("nEstimators", "number", "The number of trees asked for"),
    field("stagesKeptByEarlyStopping", "number | null", "The number of trees kept by the early stopping; null without it"),
    field("learningRate", "number", "The learning rate used"),
    field("init", "number | number[]", "The score before the first tree. More than two classes: one for each class"),
    ...IMPORTANCES,
  ],
  mlp: [
    field("task", "string", "The task", values({ '"regression"': "A quantity", '"binary"': "Two classes", '"multiclass"': "Three classes or more" })),
    field("widths", "number[]", "The size of each layer, from the columns to the output"),
    field("lossHistory", "number[]", "The loss of each epoch"),
    field("finalLoss", "number", "The loss of the model kept"),
    field("earlyStoppedEpoch", "number | null", "The epoch where the early stopping stopped; null without it"),
    field("layerActivations", "string[] | null", "The activation of each hidden layer, when you gave **layerActivations**"),
    field("lbfgsIterations", "number | undefined", 'With `optimizer: "lbfgs"`: the iterations done'),
  ],
  kmeans: [
    field("centers", "Array<Record<string, number>>", "The centre of each cluster: its value in each column"),
    field("inertia", "number", "The sum of the squared distances to the centres"),
    field("nIter", "number", "The iterations done"),
  ],
  isolation_forest: [
    field("offset", "number", "The limit: a row is an anomaly when its score is above − **offset**"),
    field("maxSamples", "number", "The rows drawn for each tree"),
    field("nEstimators", "number", "The number of trees"),
    field("note", "string", "How to read the score"),
  ],
  calibrated: [
    field("base", "string", "The classifier inside"),
    field("method", "string", "The calibration", values({ '"sigmoid"': "Platt scaling", '"isotonic"': "Isotonic regression" })),
    field("ensemble", "boolean", "Whether the models of the folds are averaged"),
    field("calibratedOutput", "string", "What is calibrated", values({ '"decision"': "The decision scores of the classifier", '"proba"': "Its probabilities" })),
    field("members", "number", "The number of models inside"),
    field("calibrators", "unknown[][]", "The calibration of each model and class: `{ a, b }` for `\"sigmoid\"`, the number of steps of the curve, `{ thresholds }`, for `\"isotonic\"`"),
  ],
};
