# LogisticRegression

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`LogisticRegression` is the model `logistic_regression`: linear classifier on the log-odds; multinomial (softmax) loss for more than two classes, or one-vs-rest. Penalty L2 or none (L-BFGS), L1 or Elastic Net (accelerated proximal gradient, same objective as scikit-learn's saga). Without a penalty, binary models get Wald standard errors, p-values and odds-ratio intervals.

The first model to try for classes: fast, with good probabilities and coefficients that can be explained.

Matches `sklearn.linear_model.LogisticRegression; statsmodels Logit (inference)`.

Task: Classification. Supports sample weights, class weights, probabilities, decision values.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new LogisticRegression(params?: LogisticRegressionParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **penalty** (`"l2" | "none" | "l1" | "elasticnet"`; optional, default `"l2"`): How large coefficients are held back. In scikit-learn: `penalty`.
  - `"l2"`: Every coefficient is made smaller.
  - `"none"`: No penalty: the coefficients then come with their standard errors, p-values and confidence intervals.
  - `"l1"`: Some coefficients become exactly 0: the model chooses its columns.
  - `"elasticnet"`: Both, in the shares given by **l1Ratio**.
- **C** (`number`; optional, default `1`): How free the coefficients are: a smaller value is a stronger penalty. A number > 0. Only when **penalty** is `"l2"` or `"l1"` or `"elasticnet"`: refused otherwise. In scikit-learn: `C`.
- **l1Ratio** (`number`; optional, default `0.5`): Share of l1 in elasticnet (0: only l2, 1: only l1). A number ≥ 0 and ≤ 1. Only when **penalty** is `"elasticnet"`: refused otherwise. In scikit-learn: `l1_ratio`.
- **fitIntercept** (`boolean`; optional, default `true`): Fit an intercept (otherwise the model passes through the origin). In scikit-learn: `fit_intercept`.
- **classWeight** (`"none" | "balanced"`; optional, default `"none"`): How much the rows of each class count. In scikit-learn: `class_weight`.
  - `"none"`: Every row counts the same.
  - `"balanced"`: The rows of a rare class count more: each class weighs the same in total.
- **multiClass** (`"multinomial" | "ovr"`; optional, default `"multinomial"`): How more than two classes are handled. In scikit-learn: `multi_class`.
  - `"multinomial"`: One model for all the classes (softmax).
  - `"ovr"`: One model for each class against all the others.
- **threshold** (`number`; optional, default `0.5`): Two classes: the probability above which the second class is predicted. A number ≥ 0 and ≤ 1.
- **tol** (`number`; optional, default `1e-8`): The training stops when it improves by less than this. A number > 0. In scikit-learn: `tol`.
- **maxIter** (`number`; optional, default `1000`): Largest number of iterations. A whole number ≥ 1. Only when **penalty** is `"l2"` or `"none"`: refused otherwise. In scikit-learn: `max_iter`.
- **maxIterProx** (`number`; optional, default `10000`): Largest number of iterations with the penalties l1 and elasticnet. A whole number ≥ 1. Only when **penalty** is `"l1"` or `"elasticnet"`: refused otherwise. In scikit-learn: `max_iter`, for the solvers of the L1 and elastic net penalties.
- **confidenceLevel** (`number`; optional, default `0.95`): Level of the confidence intervals of the coefficients (0.95: 95 %). A number ≥ 0.5 and < 1. Only when **penalty** is `"none"`: refused otherwise. It changes only what the report shows, not the model.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **penalty** (`string`): The penalty used.
- **coefficients** (`Record<string, number> | Array<Record<string, number>>`): The coefficient of each column, on the log-odds. More than two classes: one object for each class.
- **intercept** (`number | number[]`): The intercept. More than two classes: one for each class.
- **oddsRatios** (`Record<string, number> | Array<Record<string, number>>`): By how much the odds are multiplied when the column goes up by 1.
- **nonZero** (`number`): How many coefficients are not 0.
- **nIter** (`number`): The iterations done.
- **converged** (`boolean`): Whether it reached **tol** before the largest number of iterations.
- **inference** (`object | undefined`): Two classes and `penalty: "none"`: the statistics of the coefficients.
  - **terms** (`string[]`): The names of the lines: `const` is the intercept, then the columns.
  - **coef** (`number[]`): The coefficients.
  - **se** (`number[]`): Their standard errors.
  - **z** (`number[]`): Their z statistics (Wald).
  - **pValues** (`number[]`): Their p-values.
  - **ciLow, ciHigh** (`number[]`): Their confidence intervals.
  - **confidenceLevel** (`number`): The level of the intervals: 0.95 is 95 %.
  - **oddsRatioCiLow, oddsRatioCiHigh** (`number[]`): The confidence intervals of the odds ratios.
- **inferenceNote** (`string | undefined`): Why there are no statistics.
- **note** (`string`): How to read the coefficients.

## Differences from the reference

- Columns of different sizes: The model is fitted on centred and scaled columns (each penalty stays the one of the data's own units), until the gradient is below 1e-8 (tol; 1e-4 in scikit-learn) with at most 1,000 iterations (100 in scikit-learn): the result is the optimum itself. On columns that are not scaled, scikit-learn's default stops before it: on breast_cancer, wine and digits its probabilities are up to 0.67, 0.52 and 0.04 from the optimum; SpinoML's are within 7e-12, 2e-7 and 2e-6. Verified against the exact optimum (Newton; L-BFGS-B and active-set Newton for L1 / elastic net), not against scikit-learn's stopped solution.
- liblinear / sag / saga solvers (not offered): L-BFGS (L2 / none) and proximal gradient (L1 / elastic net) only.

## Example

```ts
import { LogisticRegression } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new LogisticRegression({ penalty: "l2", C: 0.5 });
const result = await model.train("churned", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
