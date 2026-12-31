# IsolationForest

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`IsolationForest` is the model `isolation_forest`: random trees isolate rows; rows isolated in few splits are anomalies. Scores: higher = more abnormal (−score_samples); label −1 = outlier.

To find the unusual rows, without a target.

Matches `sklearn.ensemble.IsolationForest`.

Task: Anomaly detection. Supports decision values.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new IsolationForest(params?: IsolationForestParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **nEstimators** (`number`; optional, default `100`): Number of trees. More is steadier, and slower. A whole number ≥ 1. In scikit-learn: `n_estimators`.
- **maxSamples** (`number | null`; optional, default `null`): Rows drawn for each tree: a share up to 1, a number above 1. null: 256, or all of them when there are fewer. A number > 0. In scikit-learn: `max_samples`.
- **contamination** (`number | null`; optional, default `null`): The share of unusual rows you expect: it sets the limit. null: the limit of the original method (a score of 0.5). A number > 0 and ≤ 0.5. In scikit-learn: `contamination`.
- **bootstrap** (`boolean`; optional, default `false`): Each tree learns from its own random draw of the rows. In scikit-learn: `bootstrap`.
- **maxFeatures** (`number`; optional, default `1`): How many columns are looked at for each split. A number > 0. In scikit-learn: `max_features`.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint. In scikit-learn: `random_state`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **offset** (`number`): The limit: a row is an anomaly when its score is above − **offset**.
- **maxSamples** (`number`): The rows drawn for each tree.
- **nEstimators** (`number`): The number of trees.
- **note** (`string`): How to read the score.

## Differences from the reference

- Random numbers: Sub-sampling and random splits use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Constant features: Each split draws its feature among the features that are not constant in the node, and a node becomes a leaf only when every feature is constant. scikit-learn's ExtraTreeRegressor draws among all features and moves on when it draws a constant one. Scores are compared statistically (3 000 trees, tolerance 0.015).

## Example

```ts
import { IsolationForest } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new IsolationForest({ nEstimators: 200, contamination: 0.05 });
const result = await model.train(null, trainingDataset, { features });
console.log(result.summary);
await result.model.save("isolation_forest.json");
```
