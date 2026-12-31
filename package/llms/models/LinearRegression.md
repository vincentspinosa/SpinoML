# LinearRegression

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`LinearRegression` is the model `linear_regression`: ordinary least squares, solved by SVD (rank-revealing).

To explain a quantity: each column gets a coefficient, with its p-value and its confidence interval.

Matches `sklearn.linear_model.LinearRegression`.

Task: Regression. Supports sample weights.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new LinearRegression(params?: LinearRegressionParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **fitIntercept** (`boolean`; optional, default `true`): Fit an intercept (otherwise the model passes through the origin). In scikit-learn: `fit_intercept`.
- **inference** (`boolean`; optional, default `true`): Also give the statistics of the model: standard errors, p-values, confidence intervals, F test, AIC and BIC. It changes only what the report shows, not the model.
- **confidenceLevel** (`number`; optional, default `0.95`): Level of the confidence intervals of the coefficients (0.95: 95 %). A number ≥ 0.5 and < 1. Only when **inference** is `true`: refused otherwise. It changes only what the report shows, not the model.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **coefficients** (`Record<string, number>`): The coefficient of each column.
- **intercept** (`number`): The value predicted when every column is 0.
- **rank** (`number`): How many columns bring something the others do not.
- **inferenceNote** (`string | undefined`): Why there are no statistics.
- **inference** (`object | undefined`): The statistics of the model, unless **inference** is false.
  - **terms** (`string[]`): The names of the lines: `const` is the intercept, then the columns.
  - **coef** (`number[]`): The coefficients.
  - **se** (`number[]`): Their standard errors.
  - **t** (`number[]`): Their t statistics.
  - **pValues** (`number[]`): Their p-values.
  - **ciLow, ciHigh** (`number[]`): Their confidence intervals.
  - **confidenceLevel** (`number`): The level of the intervals: 0.95 is 95 %.
  - **seHC** (`object`): Standard errors that stay right when the spread of the errors changes, in four versions.
    - **HC0, HC1, HC2, HC3** (`number[]`): One value for each line. HC3 is the most careful.
  - **sigma2** (`number`): The variance of the errors.
  - **r2, adjR2** (`number`): R², and R² adjusted for the number of columns.
  - **fStatistic, fPValue** (`number`): The F test: do the columns explain anything?.
  - **logLik, aic, bic** (`number`): The log-likelihood, and the criteria AIC and BIC (smaller is better).
  - **conditionNumber** (`number`): Above 30, some columns nearly repeat others.
  - **dfResid, dfModel, nObs** (`number`): The degrees of freedom, and the number of rows.

## Example

```ts
import { LinearRegression } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new LinearRegression({ confidenceLevel: 0.9 });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
