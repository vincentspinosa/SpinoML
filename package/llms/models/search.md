# Search the best settings

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Model › search

Trains one candidate per combination of the searched settings (grid) or per random draw (random), on this model's other settings, scores each with the evaluation protocol, and refits the best one with the full protocol. Returns a `SearchRun`: await it for the result.

Signature:
```ts
search(target: string | number | null | undefined, data: string | Dataset, options: SearchOptions & TrainOptions): SearchRun;
```

Parameters:
- **target** (`string | number | null | undefined`; required): The column to predict. A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection). A target given to them is not shown to the model: it is only compared with what the model found (metrics `ari` and `anomaly_roc_auc`). `undefined`: the training configuration's target, else the dataset's target role.
- **data** (`string | Dataset`; required): The training data: a Dataset, or a file's path.
- **options** (`SearchOptions & TrainOptions`; required): The searched settings (required: **spaces**) and the training's options.
  - **spaces** (`Record<string, unknown[] | SearchRange>`; required): The settings to search, by name, with the values to try. The names are those of the model's parameters. Give a list, `{ maxDepth: [4, 8, null] }`, or a range, `{ C: { kind: "log_uniform", low: 0.01, high: 100 } }`. A grid takes lists only.
    - **kind** (`"list" | "uniform" | "log_uniform" | "int_uniform"`; required): How the values are chosen.
      - `"list"`: Among **values**.
      - `"uniform"`: A decimal number between **low** and **high**.
      - `"log_uniform"`: The same, with as many draws between 0.01 and 0.1 as between 0.1 and 1. For a strength or a learning rate.
      - `"int_uniform"`: A whole number between **low** and **high**.
    - **low** (`number`; optional): The smallest value, for the three ranges.
    - **high** (`number`; optional): The largest value, for the three ranges.
    - **values** (`unknown[]`; optional): The values to try, for `"list"`.
  - **strategy** (`"grid" | "random"`; optional, default `"grid"`): Which candidates are tried.
    - `"grid"`: Every combination of the values.
    - `"random"`: Combinations drawn at random, as many as **iterations**.
  - **iterations** (`number`; optional, default `10`): How many candidates, for `"random"`. A whole number ≥ 1.
  - **metric** (`string`; optional, default `"auto"`): The metric that chooses the best candidate. `"auto"`: the main metric of the task. Otherwise the id of a metric, such as `"roc_auc"` or `"mae"`: [Metrics](llms/models/metrics.md) gives them all.
  - **task** (`"auto" | "regression" | "classification"`; optional, default `"auto"`): What the target holds. A column of whole numbers can hold a quantity or a class. A regressor or a classifier decides by itself; only `MLP` needs the choice.
    - `"auto"`: Decided by the type of the target and by the model.
    - `"regression"`: Quantities.
    - `"classification"`: Classes.
  - **features** (`{ include: Array<string | number> } | { exclude: Array<string | number> }`; optional, default every column with the role `"feature"`): The columns the model learns from.
    - **include** (`Array<string | number>`; optional): Only these columns: names, or numbers from 0.
    - **exclude** (`Array<string | number>`; optional): Every feature but these. Give **include** or **exclude**, not both.
  - **validationData** (`string | Dataset`; optional): Measure the model on this dataset instead of splitting. A `Dataset`, or the path of a file, with the columns of the training data. Give it as it was imported: it is prepared by the steps of the training, with the values learned on the training data. Data that look already prepared are refused.
  - **protocol** (`ProtocolOptions`; optional, default 20 % of the rows, or `"none"` without a target): How the model is measured.
    - (Its fields: in llms/models/train.md, under Model › train › options › protocol.)
  - **seed** (`string | number | bigint`; optional, default `"0"`): The seed of the split and of the steps of the script. Digits only; the same seed gives the same split. A model that draws random numbers (`RandomForestClassifier`, `KMeans`, `MLP`…) has its own **seed**, among its parameters.
  - **baselines** (`boolean`; optional, default `true`): Also measure a model that learns nothing, on the same rows. It always answers the mean, or the most frequent class. A model worth keeping does better: see **baselineSummary** of the result.
  - **permutationImportance** (`boolean | object | null`; optional, default `null`): Measure how much the model uses each column. The values of a column are shuffled, and the drop of the score is measured on rows the model has not seen. The result is in **permutationImportance**.
    - `true`: With the settings below by default.
    - `false`: Not computed.
    - `null`: Not computed.
    - **nRepeats** (`number`; optional, default `5`): How many times each column is shuffled. A whole number ≥ 1.
    - **scoring** (`string`; optional, default `"auto"`): The score whose drop is measured.
      - `"auto"`: R² for a regression, the accuracy for a classification.
      - `"r2"`: R² (regression).
      - `"neg_mean_absolute_error"`: Minus the mean absolute error (regression).
      - `"neg_root_mean_squared_error"`: Minus the root mean squared error (regression).
      - `"accuracy"`: The accuracy (classification).
      - `"balanced_accuracy"`: The balanced accuracy (classification).
      - `"neg_log_loss"`: Minus the log-loss (classification, with probabilities).
      - `"roc_auc"`: The ROC AUC (two classes).
    - **seed** (`string | number | bigint`; optional, default the seed of the training): The seed of the shuffles: digits only.
  - **script** (`DataScript | string | object`; optional): The preparation of the data, learned again inside every training part. A `DataScript`, the path of its file, or its object. The model keeps its steps, with the values that they learned, and applies them to new rows: see [Give new data as they are](llms/models/predict.md). When the dataset went through other steps before, the model keeps them too.
  - **config** (`string | object`; optional): The settings of an earlier training, applied first. What `result.saveTrainingConfig` wrote (a path), or what `result.toTrainingConfig()` gives. The options you write win over it. The settings of the model are not in it: `model.saveConfig` writes them.
  - **signal** (`AbortSignal`; optional): Stops the training when it is aborted. The run then throws `CancelledError`.
  - **onProgress** (`(progress: TrainingProgress) => void`; optional): A function called with the progress. The same as `run.on("progress", …)`.
    - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)

Returns:
- **result** (`SearchRun`): The search in progress; awaited, a SearchResult.
  - **algorithmId** (`string`): The algorithm.
  - **strategy** (`"grid" | "random"`): How the candidates were chosen.
    - `"grid"`: Every combination.
    - `"random"`: Drawn at random.
  - **metric** (`string`): The metric that chose the best one.
  - **higherIsBetter** (`boolean`): Whether a larger score is better.
  - **evalSet** (`string`): The rows the scores come from: `test` or `validation`.
  - **trials** (`SearchTrialView[]`): Every candidate.
    - **index** (`number`): Its position, from 0.
    - **params** (`Record<string, unknown>`): The settings tried.
    - **score** (`number | null`): Its score; null when it failed.
    - **std** (`number | null`): The standard deviation of the score over the fits.
    - **error** (`string | null`): Why it failed.
    - **ms** (`number`): Its time in milliseconds.
  - **bestIndex** (`number | null`): The position of the best candidate in **trials**.
  - **tiedBest** (`number[]`): The candidates with the same score as the best one.
  - **bestParams** (`Record<string, unknown> | null`): The best settings.
  - **bestScore** (`number | null`): The best score.
  - **best** (`TrainingResult | null`): The best candidate, trained and measured again; null when every candidate failed.
  - `useBest(): Model`: A model with the best settings, not trained: the other settings are those of your model.

Example:
```ts
import { RandomForestClassifier } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new RandomForestClassifier();
const searchResult = await model.search("churned", trainingDataset, { features, spaces: { nEstimators: [100, 300], maxDepth: [4, 8, null] } });
console.log(searchResult.bestParams, searchResult.bestScore);
const bestModel = searchResult.useBest();
console.log(bestModel.params);
```
