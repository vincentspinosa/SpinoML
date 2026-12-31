# RandomForestRegressor

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`RandomForestRegressor` is the model `random_forest_regressor`: many trees on bootstrap samples with random feature subsets; predictions are averaged (probabilities for classification).

Curves and combinations of columns, without scaling and with little to adjust.

Matches `sklearn.ensemble.RandomForestRegressor`.

Task: Regression. Supports sample weights.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new RandomForestRegressor(params?: RandomForestRegressorParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **nEstimators** (`number`; optional, default `100`): Number of trees. More is steadier, and slower. A whole number ≥ 1. In scikit-learn: `n_estimators`.
- **criterion** (`"squared_error" | "absolute_error" | "poisson"`; optional, default `"squared_error"`): What a split improves. In scikit-learn: `criterion`.
  - `"squared_error"`: The squared error: each leaf predicts the mean of its rows.
  - `"absolute_error"`: The absolute error: each leaf predicts the median of its rows. Slower, less sensitive to extreme values.
  - `"poisson"`: The Poisson deviance, for counts (0, 1, 2…). The target can't be negative.
- **maxDepth** (`number | null`; optional, default `null`): Largest number of successive splits in a tree. null: no limit. A whole number ≥ 1. In scikit-learn: `max_depth`.
- **minSamplesSplit** (`number`; optional, default `2`): A group with fewer rows isn't split any more. A whole number ≥ 2. In scikit-learn: `min_samples_split`.
- **minSamplesLeaf** (`number`; optional, default `1`): Each final group keeps at least this many rows. A larger value gives a simpler model. A whole number ≥ 1. In scikit-learn: `min_samples_leaf`.
- **minImpurityDecrease** (`number`; optional, default `0`): A split is made only when it improves the tree by at least this much. A number ≥ 0. In scikit-learn: `min_impurity_decrease`.
- **maxLeafNodes** (`number | null`; optional, default `null`): Largest number of final groups in a tree: the best splits are made first. null: no limit. A whole number ≥ 2. In scikit-learn: `max_leaf_nodes`.
- **minWeightFractionLeaf** (`number`; optional, default `0`): Each final group holds at least this share of the total weight of the rows. A number ≥ 0 and ≤ 0.5. In scikit-learn: `min_weight_fraction_leaf`.
- **maxFeatures** (`"all" | "sqrt" | "log2" | "number"`; optional, default `"all"`): How many columns are looked at for each split. In scikit-learn: `max_features`.
  - `"all"`: Every column.
  - `"sqrt"`: The square root of the number of columns. The trees differ more from each other.
  - `"log2"`: The base-2 logarithm of the number of columns.
  - `"number"`: The number or the share given in **maxFeaturesValue**.
- **maxFeaturesValue** (`number`; optional, default `1`): The columns looked at for each split: a share below 1, a number from 1. A number > 0. Only when **maxFeatures** is `"number"`: refused otherwise. In scikit-learn: `max_features`, as a number.
- **splitter** (`"best" | "random"`; optional, default `"best"`): How the cuts are searched.
  - `"best"`: The best cut of each column is searched.
  - `"random"`: One cut is drawn at random for each column, and the best of them is kept: faster, and the trees differ more.
- **ccpAlpha** (`number`; optional, default `0`): How much a tree is cut after its growth: larger values give smaller trees. 0: not cut. A number ≥ 0. In scikit-learn: `ccp_alpha`.
- **bootstrap** (`boolean`; optional, default `true`): Each tree learns from its own random draw of the rows. In scikit-learn: `bootstrap`.
- **oobScore** (`boolean`; optional, default `false`): Also measure each row with the trees that did not see it (R² or accuracy). Only when **bootstrap** is `true`: refused otherwise. In scikit-learn: `oob_score`.
- **maxSamples** (`number | null`; optional, default `null`): Rows drawn for each tree: a share up to 1, a number above 1. null: as many as there are. A number > 0. Only when **bootstrap** is `true`: refused otherwise. In scikit-learn: `max_samples`.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint. In scikit-learn: `random_state`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **nEstimators** (`number`): The number of trees.
- **oobScore** (`number | null`): R² on the rows that each tree did not see, when **oobScore** is true.
- **importances** (`Record<string, number>`): The importance of each column. They add up to 1.
- **importanceNote** (`string`): How they are computed, and their limits.

## Differences from the reference

- Random numbers: Bootstrap samples and random feature subsets use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Equal impurity decreases: Splits whose impurity decreases agree to 1e-12 (relative) are treated as equal and the first one found is kept, and a decrease within 1e-12 of the parent impurity's rounding counts as 0. scikit-learn compares the rounded floats and draws the feature order at random, so on exact ties the chosen split (not the fit quality) can differ. The absolute-error criterion is verified against an exact-arithmetic CART.
- Sample weights with cost-complexity pruning (not offered): Sample weights combined with ccp_alpha > 0 are refused.
- Weighted absolute-error and Poisson criteria (not offered): Sample weights combined with the absolute_error or poisson criterion are not offered (scikit-learn's weighted median / weighted Poisson are not reproduced).

## Example

```ts
import { RandomForestRegressor } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new RandomForestRegressor({ nEstimators: 200, maxDepth: 8 });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
