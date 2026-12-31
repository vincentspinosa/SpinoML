# DummyRegressor

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`DummyRegressor` is the model `dummy_regressor`: predicts the training mean (or median) for every row. R² of the mean baseline is ≤ 0 on held-out data.

A baseline: any model worth keeping does better.

Matches `sklearn.dummy.DummyRegressor`.

Task: Regression.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new DummyRegressor(params?: DummyRegressorParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **strategy** (`"mean" | "median"`; optional, default `"mean"`): The value that is always predicted. In scikit-learn: `strategy`.
  - `"mean"`: The mean of the training rows.
  - `"median"`: The median of the training rows.

## Example

```ts
import { DummyRegressor } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new DummyRegressor({ strategy: "median" });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
