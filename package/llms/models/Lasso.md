# Lasso

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`Lasso` is the model `lasso`: least squares with an L1 penalty (sparse coefficients), coordinate descent with a duality-gap stop.

As a linear regression, when many columns are useless: some coefficients become exactly 0.

Matches `sklearn.linear_model.Lasso`.

Task: Regression.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new Lasso(params?: LassoParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **alphaSelection** (`"fixed" | "cv"`; optional, default `"fixed"`): How the strength of the penalty is chosen. In scikit-learn: the class `LassoCV`.
  - `"fixed"`: The strength is **alpha**.
  - `"cv"`: The best of **nAlphas** strengths, chosen by cross-validation inside the training rows.
- **alpha** (`number`; optional, default `1`): Strength of the penalty: larger values put more coefficients at 0. A number ≥ 0. Only when **alphaSelection** is `"fixed"`: refused otherwise. In scikit-learn: `alpha`.
- **nAlphas** (`number`; optional, default `100`): Number of strengths tried when alpha is chosen by cross-validation. A whole number ≥ 2. Only when **alphaSelection** is `"cv"`: refused otherwise. In scikit-learn: `n_alphas` of `LassoCV`.
- **eps** (`number`; optional, default `0.001`): The smallest strength tried, as a share of the largest. A number > 0 and < 1. Only when **alphaSelection** is `"cv"`: refused otherwise. In scikit-learn: `eps` of `LassoCV`.
- **cvFolds** (`number`; optional, default `5`): Number of parts of that cross-validation. A whole number ≥ 2. Only when **alphaSelection** is `"cv"`: refused otherwise. In scikit-learn: `cv` of `LassoCV`.
- **fitIntercept** (`boolean`; optional, default `true`): Fit an intercept (otherwise the model passes through the origin). In scikit-learn: `fit_intercept`.
- **tol** (`number`; optional, default `0.0001`): The training stops when the coefficients change less than this. A number > 0. In scikit-learn: `tol`.
- **maxIter** (`number`; optional, default `1000`): Largest number of passes over the columns. A whole number ≥ 1. In scikit-learn: `max_iter`.
- **selection** (`"cyclic" | "random"`; optional, default `"cyclic"`): The order in which the columns are corrected. In scikit-learn: `selection`.
  - `"cyclic"`: One column after the other.
  - `"random"`: A column drawn at random each time: sometimes faster.
- **positive** (`boolean`; optional, default `false`): Allow no negative coefficient. In scikit-learn: `positive`.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint. In scikit-learn: `random_state`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **coefficients** (`Record<string, number>`): The coefficient of each column.
- **intercept** (`number`): The value predicted when every column is 0.
- **nonZero** (`number`): How many coefficients are not 0.
- **dualGap** (`number`): How far the solution can be from the best one.
- **nIter** (`number`): The passes over the columns.
- **converged** (`boolean`): Whether it reached **tol** before **maxIter**.
- **alpha** (`number`): The strength used.
- **alphaPath** (`Array<{ alpha: number; cvMse: number }> | undefined`): With `alphaSelection: "cv"`: each strength tried, and its error.

## Differences from the reference

- Random numbers: selection=random coordinate order use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Gap-safe screening, sparse and multi-task variants (not offered): Dense coordinate descent only.

## Example

```ts
import { Lasso } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new Lasso({ alphaSelection: "cv", cvFolds: 5 });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
