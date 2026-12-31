# GradientBoostingRegressor

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`GradientBoostingRegressor` is the model `gradient_boosting_regressor`: shallow regression trees added one at a time, each fitted to the gradient of the loss (log-loss for classification).

Often the most accurate on tables, once its settings are searched.

Matches `sklearn.ensemble.GradientBoostingRegressor`.

Task: Regression. Supports sample weights.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new GradientBoostingRegressor(params?: GradientBoostingRegressorParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **loss** (`"squared_error" | "absolute_error" | "huber" | "quantile"`; optional, default `"squared_error"`): Which errors are reduced. In scikit-learn: `loss`.
  - `"squared_error"`: The squared error: predicts the mean.
  - `"absolute_error"`: The absolute error: predicts the median, less sensitive to extreme values.
  - `"huber"`: Squared for small errors, absolute for large ones. **alpha** says where it changes.
  - `"quantile"`: Predicts the quantile **alpha** instead of the mean.
- **nEstimators** (`number`; optional, default `100`): Number of trees, added one after the other. A whole number ≥ 1. In scikit-learn: `n_estimators`.
- **learningRate** (`number`; optional, default `0.1`): How much each tree corrects the ones before. Smaller is often better, and needs more trees. A number > 0. In scikit-learn: `learning_rate`.
- **maxDepth** (`number`; optional, default `3`): Largest number of successive splits in a tree. A whole number ≥ 1. In scikit-learn: `max_depth`.
- **minSamplesSplit** (`number`; optional, default `2`): A group with fewer rows isn't split any more. A whole number ≥ 2. In scikit-learn: `min_samples_split`.
- **minSamplesLeaf** (`number`; optional, default `1`): Each final group keeps at least this many rows. A larger value gives a simpler model. A whole number ≥ 1. In scikit-learn: `min_samples_leaf`.
- **subsample** (`number`; optional, default `1`): Share of the rows drawn for each tree. Below 1, the trees differ more. A number > 0 and ≤ 1. In scikit-learn: `subsample`.
- **alpha** (`number`; optional, default `0.9`): With quantile: the quantile to predict. With huber: the quantile of the errors above which they count less. A number > 0 and < 1. Only when **loss** is `"huber"` or `"quantile"`: refused otherwise. In scikit-learn: `alpha`.
- **maxFeatures** (`"all" | "sqrt" | "log2" | "number"`; optional, default `"all"`): How many columns are looked at for each split. In scikit-learn: `max_features`.
  - `"all"`: Every column.
  - `"sqrt"`: The square root of the number of columns. The trees differ more from each other.
  - `"log2"`: The base-2 logarithm of the number of columns.
  - `"number"`: The number or the share given in **maxFeaturesValue**.
- **maxFeaturesValue** (`number`; optional, default `1`): The columns looked at for each split: a share below 1, a number from 1. A number > 0. Only when **maxFeatures** is `"number"`: refused otherwise. In scikit-learn: `max_features`, as a number.
- **minImpurityDecrease** (`number`; optional, default `0`): A split is made only when it improves the tree by at least this much. A number ≥ 0. In scikit-learn: `min_impurity_decrease`.
- **nIterNoChange** (`number | null`; optional, default `null`): Early stopping: stop when the loss of the rows kept aside has not improved by tol for this many trees. null: no early stopping. A whole number ≥ 1. In scikit-learn: `n_iter_no_change`.
- **validationFraction** (`number`; optional, default `0.1`): Early stopping: the share of the training rows kept aside to watch the loss. A number > 0 and < 1. In scikit-learn: `validation_fraction`.
- **tol** (`number`; optional, default `0.0001`): Early stopping: a smaller improvement of the loss doesn't count. A number ≥ 0. In scikit-learn: `tol`.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint. In scikit-learn: `random_state`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **nEstimators** (`number`): The number of trees asked for.
- **stagesKeptByEarlyStopping** (`number | null`): The number of trees kept by the early stopping; null without it.
- **learningRate** (`number`): The learning rate used.
- **init** (`number`): The value before the first tree.
- **importances** (`Record<string, number>`): The importance of each column. They add up to 1.
- **importanceNote** (`string`): How they are computed, and their limits.

## Differences from the reference

- Random numbers: Row subsampling and random feature subsets use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Equal split gains: Splits whose Friedman gains agree to 1e-12 (relative) are treated as equal and the first one (feature order, then threshold) is kept, as scikit-learn's first-maximum rule does on exact ties; scikit-learn compares the rounded floats, so on such near-ties the two can choose different splits. Verified against an exact-arithmetic reimplementation of scikit-learn's boosting (tests/accuracy/models/gradient_boosting_regressor).
- Sample weights with other losses (not offered): Sample weights are supported with the squared-error loss only.
- Cost-complexity pruning (not offered): ccp_alpha is not offered for boosting trees.

## Example

```ts
import { GradientBoostingRegressor } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new GradientBoostingRegressor({ nEstimators: 200, learningRate: 0.05 });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
