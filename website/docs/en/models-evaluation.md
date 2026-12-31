`model.train(target, data, options)` trains a model, measures it on rows it has not seen, and returns a `TrainingResult`. This page explains how the measure works, and what the result holds. Every option is described in [Model.train](#/docs/models/Model/train).

## Ways to measure a model {#protocols}

By default, 20 % of the rows, chosen at random, are kept to measure the model. **protocol** chooses another way:

| `protocol.kind` | What it does | When to use it |
|---|---|---|
| `"holdout"` (default) | One training part, one test part. **test** is the share of the test part (0.2) | Quick. The score depends on which rows fall in the test part |
| `"train_val_test"` | Also a validation part (**validation**) | To choose between models on the validation part, and keep the test part for the end |
| `"kfold"` | **nFolds** parts (5); each one is the test part once | A more reliable score, with its spread |
| `"stratified_kfold"` | The same, with the same share of each class in every part; repeated with **nRepeats** | Classification, above all with a rare class |
| `"repeated_kfold"` | k-fold, repeated **nRepeats** times (3) with other parts | Small datasets |
| `"group_kfold"` | The rows of one group (**groupColumn**) stay together | Several rows per patient, customer, machine… |
| `"temporal"` | Trains on the earliest rows, tests on the latest (**timeColumn**) | Data in time, when the model will predict the future |
| `"time_series_cv"` | The same, several times | Data in time, with a more reliable score |
| `"none"` | No measure: trains on every row | The model is already chosen. The scores are on the training rows, and too optimistic |

```ts
import { Dataset, GradientBoostingRegressor } from "spinoml";

const dataset = await Dataset.load("houses.csv");
const result = await new GradientBoostingRegressor().train("price", dataset, {
  protocol: { kind: "kfold", nFolds: 5 },
  seed: 42,
});
console.log(result.summary.test);
```

**validationData** measures the model on a separate dataset instead. Give it as it is, like the training data: it is prepared by the same steps, with the values learned on the training rows. **seed** fixes the split. A model that draws random numbers, such as a random forest, has its own **seed** among its parameters. The same seeds, data and settings give the same result on any machine.

> [!TIP]
> Keep a test dataset apart until the end, and predict it once the model is chosen: it gives the final score. Give it to **predict** as it is, not prepared. Scores used to choose a model are slightly optimistic.

## The final model {#final-model}

The scores come from the measure above. The model you get in `result.model` is then trained on all the training rows.

## What the result holds {#outputs}

- `result.summary`: each metric for each part (`test`, `train`, `validation`): its mean, its spread, its smallest and largest values over the fits. A clustering has no test: its metrics are in `result.summary.train`, computed on the prepared columns.
- `result.baselineSummary`: the same for a model that learns nothing, which always answers the mean or the most frequent class. A model worth keeping does better.
- `result.splits`: each fit, with its own metrics, their confidence intervals and its warnings.
- `result.outputs`: the predictions on the rows the model has not seen.
- `result.introspection`: what the model learned, such as its coefficients or the importance of each feature.
- `result.warnings`: read them. They say when a model has not converged, when the same rows are in the training and test parts, when a feature is made from the target, when rows without a target were left out, or when a step such as `lag` reads rows that are not in the order of time.

**saveReport** writes everything as a page (HTML) or a text (Markdown), and `Chart.create("roc", { result })` draws it. Every metric is explained in [Metrics](#/docs/models/metrics).

## Searching the best settings {#search}

`model.search` trains the model with several values of its settings, scores each candidate the way you chose above, and trains the best one again:

```ts
import { DataScript, Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const searchResult = await new RandomForestClassifier().search("churned", dataset, {
  script,
  spaces: { nEstimators: [100, 300], maxDepth: [4, 8, null] },
  protocol: { kind: "stratified_kfold", nFolds: 5 },
});
console.log(searchResult.bestParams, searchResult.bestScore);
```

Without a target, a search also chooses the number of groups of a clustering. The candidates are compared by their silhouette, from -1 to 1, where higher is better:

```ts
import { DataScript, Dataset, KMeans } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = new DataScript("Scale").add("scale_standard", { columns: ["age", "income"] });
const searchResult = await new KMeans().search(null, dataset, {
  script,
  features: { include: ["age", "income"] },
  spaces: { nClusters: [2, 3, 4, 5, 6, 7, 8] },
});
console.log(searchResult.bestParams, searchResult.bestScore);
```

## Pause and resume {#pause}

The neural network (`MLP`) trained in epochs can pause. It stops at the end of an epoch and keeps its exact state: weights, optimizer, random generator. It then continues exactly where it stopped, and gives the same model as a training without a pause.

- `trainingRun.pause()` and `trainingRun.resume()` in the same process;
- `checkpoint: { everyEpochs: 10, directory: "checkpoints" }` writes a file every 10 epochs, and `resumeFrom: "checkpoints/…json"` continues from it later, even in another process;
- `trainingRun.checkpointJSON()` gives the same state as an object, to keep it in a database.

The training that continues must have the same model, data, target and options. Otherwise, it throws `CheckpointMismatchError`.
