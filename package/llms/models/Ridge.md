# Ridge

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`Ridge` is the model `ridge`: least squares with an L2 penalty α‖w‖², solved by SVD.

As a linear regression, when the columns are many or repeat each other: the penalty keeps the coefficients stable.

Matches `sklearn.linear_model.Ridge(solver='svd')`.

Task: Regression. Supports sample weights.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new Ridge(params?: RidgeParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **alphaSelection** (`"fixed" | "loo"`; optional, default `"fixed"`): How the strength of the penalty is chosen. In scikit-learn: the class `RidgeCV`.
  - `"fixed"`: The strength is **alpha**.
  - `"loo"`: The best strength of **alphas**, chosen by leave-one-out error on the training rows.
- **alpha** (`number`; optional, default `1`): Strength of the penalty: larger values make the coefficients smaller. A number ≥ 0. Only when **alphaSelection** is `"fixed"`: refused otherwise. In scikit-learn: `alpha`.
- **alphas** (`number[]`; optional, default `[0.1,1,10]`): The strengths to try when alpha is chosen by cross-validation. A list of numbers. Only when **alphaSelection** is `"loo"`: refused otherwise. In scikit-learn: `alphas` of `RidgeCV`.
- **fitIntercept** (`boolean`; optional, default `true`): Fit an intercept (otherwise the model passes through the origin). In scikit-learn: `fit_intercept`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **coefficients** (`Record<string, number>`): The coefficient of each column.
- **intercept** (`number`): The value predicted when every column is 0.
- **rank** (`number`): How many columns bring something the others do not.
- **alpha** (`number`): The strength used: the best of **alphas** when it was searched.
- **effectiveDf** (`number`): How many free coefficients the model is worth.
- **gcv, looMse** (`number`): Two estimates of the error on new rows: generalized cross-validation, and leave-one-out.
- **alphaPath** (`object[] | undefined`): With `alphaSelection: "loo"`: each strength tried, and its error.

## Example

```ts
import { Ridge } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new Ridge({ alphaSelection: "loo", alphas: [0.1, 1, 10] });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
