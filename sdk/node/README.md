# SpinoML for Node.js

**SpinoML NodeJS is the npm package of [SpinoML](https://github.com/vincentspinosa/SpinoML): data preprocessing, 24 types of ML models and data visualization, with the same engine and the same code as the [No-Code website](https://spinoml.com), on your own machine.** It is free, open source (MIT) and private: it makes no network request.

```bash
npm install spinoml
```

- **Package:** [npmjs.com/package/spinoml](https://www.npmjs.com/package/spinoml)
- **Documentation:** [the NodeJS Documentation](https://spinoml.com/#/docs/nodejs) documents every module, class, function and parameter, with an example for each.
- **Changes:** each version's notes are in [`CHANGELOG.md`](CHANGELOG.md).
- **The same files as No-Code:** a script, a model, a training configuration, a report, predictions or a chart written by the package opens in the No-Code website, and the other way round.

## Contents

- [Requirements](#requirements)
- [Get started](#get-started)
- [The modules](#the-modules)
- [Data: load, inspect, fix, cells](#data-load-inspect-fix-cells)
- [Preprocessing: DataScript and splits](#preprocessing-datascript-and-splits)
- [Models: train, search, predict](#models-train-search-predict)
- [Charts](#charts)
- [Command line](#command-line)
- [Errors](#errors)
- [The algorithms](#the-algorithms)
- [File formats and compatibility](#file-formats-and-compatibility)
- [Privacy and offline use](#privacy-and-offline-use)
- [Proving scientific accuracy](#proving-scientific-accuracy)
- [Licence and credits](#licence-and-credits)

## Requirements

- **Node.js 22 or later**, on Linux, macOS or Windows. The engine is WebAssembly, shipped in the package: there is no native build step.
- **ES modules:** import the package with `import`; `require()` is not supported. In your project, set `"type": "module"` in `package.json` (or use `.mjs` / `.mts` files).
- **TypeScript:** the type declarations are included.
- **Dependencies** (installed with the package): [Apache ECharts](https://echarts.apache.org) 6.1.0, [math.js](https://mathjs.org) 15.3.0 and [Papa Parse](https://www.papaparse.com) 5.7.2.
- **Optional packages**, only for PNG and PDF charts: `@resvg/resvg-js` (PNG and PDF) and `jpeg-js` (PDF). SVG, CSV, JSON and HTML charts need nothing more.

```bash
npm install @resvg/resvg-js jpeg-js
```

## Get started

```ts
import { Dataset, DataScript, type SplitDatasets } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";
import { Chart } from "spinoml/charts";

const dataset = (await Dataset.tutorial()).setTarget("diagnosis");

const script = new DataScript("Tutorial");
script.add("drop_column_by_index", { index: 1 }).add("scale_minmax", { columns: { rules: [{ by: "type", types: ["numeric"] }] }, low: 0, high: 1 });
script.output = { mode: "train_val", percentages: [80, 20], stratify_by: null };
const split_datasets = (await script.run(dataset)) as SplitDatasets;

const result = await new LogisticRegression().train("diagnosis", split_datasets.train, { validation_data: split_datasets.validation });
console.log(result.summary);
await result.model.save("tutorial_model.json");

const predictions = await result.model.predict(await Dataset.tutorial(), { start: 0, stop: 20 });
console.log(predictions.predictions, predictions.metrics.values);
const confusion_chart = await Chart.create("confusion", { output: predictions });
await confusion_chart.save("tutorial_confusion.svg");
```

The tutorial dataset (Breast Cancer Wisconsin, Diagnostic) ships in the package. The script splits the rows before the scaling learns its minimum and maximum, so nothing about the validation rows leaks into the model, and the model file keeps the preprocessing: raw new rows go through it before the prediction. Run the file with `node get-started.ts` (Node.js 22.18 or later runs TypeScript directly) or `npx tsx get-started.ts`.

## The modules

| Import | What it holds |
|---|---|
| `spinoml` | Everything below except the preprocessing functions, plus `SpinoML` (the runtime) and the error classes |
| `spinoml/data` | `Dataset`, `DataScript`, `Data`, `fixData`, `describeDataset`, `checkCell`, `setCell`, printing and profiles |
| `spinoml/preprocessing` | The 108 preprocessing functions, and one sub-module per category (`spinoml/preprocessing/scaling`, `…/missing`, `…/text`…) |
| `spinoml/models` | `Model`, the 26 model classes, `TrainingRun`, `TrainingResult`, `TrainedModel`, `SearchRun`, `PredictionRun`, `predictMany`, `compareModels` |
| `spinoml/charts` | `Chart`, `Dashboard`, `listChartKinds` |

Computations run on worker threads, each with its own engine (by default one per processor core, minus one), so your code is never blocked and several trainings or predictions run at once. `SpinoML.configure({ workers })` sets their number; `SpinoML.close()` stops them. One engine handles at most 4 GB of memory (32-bit WebAssembly), and one training uses one core.

## Data: load, inspect, fix, cells

`Dataset.load` reads a CSV, TSV or TXT file exactly as the No-Code Import page does: the encoding, separator, header, decimal mark, thousands separator, missing-value spellings, date formats and column types are detected. Every detection can be set instead (`encoding`, `separator`, `header`, `decimal`, `thousands`, `missing_tokens`, `date_format`, `columns` for column types, `roles`, `target`, `id_column`…).

```ts
import { Dataset, printDataset, printProfile, describeDataset, checkCell, setCell } from "spinoml/data";

const dataset = await Dataset.load("customers.tsv", { separator: "\t", target: "churned", columns: [{ name: "age", type: "Integer" }] });
console.log(dataset.n_rows, dataset.columns);
console.log(dataset.profile.summary, dataset.profile.missing_values);
printDataset(dataset, { nb_rows_to_print: 10, start_with_row: 100, step: 5 });
printProfile(dataset);

const dataset_size = await describeDataset("customers.tsv");
const first_income = await checkCell(0, "income", dataset);
const previous_income = await setCell(0, "income", "52000", dataset);
console.log(dataset_size, first_income, previous_income, dataset.version);
```

**Fixing a file.** A file that cannot be imported as it is (rows of different lengths, empty or duplicate column names, values written in several formats) is still loaded, with `dataset.needs_fixing` saying why. `fixData` applies No-Code's Fix Dataset steps and writes a Fix script that No-Code opens:

```ts
import { fixData } from "spinoml/data";

const fix_report = await fixData("messy_customers.csv", "customers_fixed.csv");
console.log(fix_report.problems_found, fix_report.steps_applied);
await fix_report.saveFixScript("customers_fix.json");
```

`drop_empty` is `false` by default: fully empty rows and columns are kept. Missing values can be handled through the normal DataScript preprocessing workflow, which provides proper missing-value handling methods. Users should enable dropping empty rows/columns only when they are certain they do not want to use a mathematical imputation or other preprocessing method for those values.

## Preprocessing: DataScript and splits

A `DataScript` is No-Code's Script Builder: steps, and a download section that says what the script produces (the whole dataset, or train / test, train / validation or train / validation / test parts, stratified and seeded). It reads and writes No-Code's script files, and `Data.run` runs any script file:

```ts
import { Data, Dataset, DataScript } from "spinoml/data";

const processed_parts = await Data.run("data_script.json", "dataset.csv", "dataset_processed.csv");
console.log(processed_parts);

const [customers_dataset, orders_dataset] = await Dataset.loadMany(["customers.csv", "orders.csv"]);
const joined_dataset = await Data.run("join_script.json", [customers_dataset, orders_dataset]);
console.log(joined_dataset);

const script = new DataScript("Customers");
script.add("impute_simple", { columns: ["income"], strategy: "median" }).add("one_hot", { columns: ["city"] });
console.log(script.validate(customers_dataset));
await script.save("customers_script.json");
```

**Splits without leakage.** When a script splits the data, the split happens first, and the steps that learn from the data (scalers, imputers, encoders) learn from the training part only. A script given to `train` (`{ script }`) is refitted inside every training part of the evaluation.

**Each step as a function.** Every operation is also a function that takes a `Dataset` and returns a new one (the input is kept as it was). Called directly, a step that learns from the data learns from every row: fine to explore, not to evaluate a model.

```ts
import { Dataset } from "spinoml/data";
import { scaleStandard } from "spinoml/preprocessing/scaling";
import { missing, oneHot, expression } from "spinoml/preprocessing";

const raw_dataset = await Dataset.load("customers.csv");
const imputed_dataset = await missing.imputeSimple(raw_dataset, { columns: ["age"], strategy: "median" });
const scaled_dataset = await scaleStandard(imputed_dataset, { columns: ["age", "income"] });
const encoded_dataset = await oneHot(scaled_dataset, { columns: ["city"] });
const new_dataset = await expression(encoded_dataset, { name: "age_x_income", formula: "[age] * [income]" });
console.log(new_dataset.lineage);
```

## Models: train, search, predict

```ts
import { MLP, Model, predictMany, compareModels, PredictionRun } from "spinoml/models";
import { DataScript } from "spinoml/data";

const script = await DataScript.load("tutorial_script.json");
const training_run = new MLP({ hidden_layers: [64, 32], epochs: 30 }).train("diagnosis", "breast_cancer.csv", {
  script,
  protocol: { kind: "stratified_kfold", n_folds: 5 },
  checkpoint: { every_epochs: 10, directory: "checkpoints" },
});
training_run.on("epoch", (epoch_info: { epoch: number; loss: number }) => console.log(epoch_info.epoch, epoch_info.loss));
const result = await training_run;
console.log(result.summary, result.history);
await result.model.save("mlp_model.json");
await result.saveReport("mlp_report.html");

const trained_models = [await Model.load("mlp_model.json"), await Model.load("forest_model.json")];
const model_outputs = await predictMany(trained_models, "test.csv");
console.log((await compareModels(model_outputs)).ranking);
await (await PredictionRun.of(model_outputs)).save("prediction_run.json");
```

- **Every model class** (`LogisticRegression`, `RandomForestClassifier`, `KMeans`, `MLP`…) takes its parameters in snake_case; an omitted one takes the No-Code default. Invalid values throw `OptionError` at once.
- **`train`** runs No-Code's Train a Model: the same evaluation protocols (hold-out, k-fold, stratified, repeated and group k-fold, leave-one-out, time series…), metrics and baselines. It returns a `TrainingRun`: await it for the `TrainingResult`, follow its events with `on`, and `cancel` it. The MLP trained in epochs can also `pause` at a checkpoint and `resume` on the same trajectory, even in another process (`resume_from`).
- **`search`** runs a grid or random hyperparameter search and refits the best candidate.
- **`predict`** runs No-Code's Predict: the model's kept preprocessing is replayed on raw rows, and rows outside the training data are flagged.

**Model outputs.** `predict` returns the predictions, the probabilities (`proba`, with `class_labels`), anomaly scores, PCA components, the extrapolation flags, and `metrics`. The metrics are computed only when the rows hold the target: `metrics.status` is then `"computed"`, and otherwise says why not (`"no_ground_truth"`, `"not_applicable"`, `"unavailable"`). Each metric comes with its direction and, where it applies, a confidence interval. `metadata` records where the prediction comes from (dataset fingerprint, model fingerprint, versions, seed, threshold, rows, preprocessing replayed).

## Charts

```ts
import { Chart, Dashboard, listChartKinds } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
console.log(listChartKinds("data").map((chart_kind) => chart_kind.kind));
const histogram_chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
await histogram_chart.save("income_histogram.svg");
const dashboard = new Dashboard("Customers").add(histogram_chart).add(await Chart.create("correlation_heatmap", { dataset }));
await dashboard.save("customers_dashboard", { format: "svg" });
```

The 52 chart kinds of Visualize Data are computed by the engine and drawn with Apache ECharts in No-Code's publication style. `save` writes `.svg`, `.png`, `.pdf` (the chart document embedded, so `Chart.load` draws it again), `.csv` (the values), `.json` (the chart document) or `.html` (a standalone page). Charts are drawn from a dataset, a training result (`{ result }`), prediction outputs (`{ output }`), an outputs file or a prediction run.

## Command line

The package installs the `spinoml` command (`npx spinoml --help`):

```bash
npx spinoml fix messy_customers.csv -o customers.csv
npx spinoml run customers_script.json customers.csv -o customers_prepared.csv
npx spinoml print customers.csv --rows 10 --include age,income
npx spinoml profile customers.csv --save customers_profile.json
npx spinoml train random_forest_classifier churned customers.csv -o churn_model.json
npx spinoml predict churn_model.json new_customers.csv -o predictions.csv
npx spinoml chart histogram customers.csv --columns income -o income_histogram.svg
```

Exit codes: 0 done, 1 error, 2 cancelled, 3 paused. During `train`, Ctrl+C once pauses a pausable training (otherwise cancels it), twice stops it at once.

## Errors

Every error is a `SpinoMLError` subclass with a stable `code`, a message in No-Code's wording where it has one, and `details`: `FileError`, `EncodingError`, `CsvError`, `DatasetNeedsFixingError`, `OptionError`, `ColumnNotFoundError` (with `details.suggestions`), `ColumnTypeError`, `ModelFormatError`, `UnsupportedFormatError`, `UnsupportedOperationError`, `SchemaMismatchError`, `PreprocessingStateError`, `RowSelectionError`, `ScriptError` (`ScriptFormatError`, `ScriptValidationError`, `ScriptInputError`), `SplitError`, `FixFailedError`, `CellIndexError`, `OutputCollisionError`, `StaleDatasetError`, `CheckpointMismatchError`, `CancelledError`, `EngineError` and `OptionalDependencyError`. They are ordinary thrown errors (rejected promises): the library never exits the process.

```ts
import { OptionError, SpinoMLError } from "spinoml";
import { LogisticRegression } from "spinoml/models";

try {
  new LogisticRegression({ c: -1 });
} catch (model_error) {
  if (model_error instanceof OptionError) console.log(model_error.message, model_error.details);
  else if (model_error instanceof SpinoMLError) console.log(model_error.code);
  else throw model_error;
}
```

## The algorithms

| Task | Model classes (algorithm id) |
|---|---|
| Regression | `LinearRegression` (`linear_regression`) · `Ridge` (`ridge`) · `Lasso` (`lasso`) · `ElasticNet` (`elastic_net`) · `SVR` (`svr`) · `KNNRegressor` (`knn_regressor`) · `DecisionTreeRegressor` (`decision_tree_regressor`) · `RandomForestRegressor` (`random_forest_regressor`) · `GradientBoostingRegressor` (`gradient_boosting_regressor`) · `MLP` (`mlp`, regression and classification) |
| Classification | `LogisticRegression` (`logistic_regression`) · `SVC` (`svc`) · `KNNClassifier` (`knn_classifier`) · `GaussianNB` (`gaussian_nb`) · `DecisionTreeClassifier` (`decision_tree_classifier`) · `RandomForestClassifier` (`random_forest_classifier`) · `GradientBoostingClassifier` (`gradient_boosting_classifier`) · `CalibratedClassifier` (`calibrated`) |
| Clustering | `KMeans` (`kmeans`) · `DBSCAN` (`dbscan`) · `AgglomerativeClustering` (`agglomerative`) · `GaussianMixture` (`gaussian_mixture`) |
| Anomaly detection | `IsolationForest` (`isolation_forest`) |
| Dimensionality reduction | `PCA` (`pca`) |
| Baselines | `DummyRegressor` (`dummy_regressor`) · `DummyClassifier` (`dummy_classifier`) |

`Model.list({ include_baselines: true })` lists them in code, and each class's page in the [NodeJS Documentation](https://spinoml.com/#/docs/nodejs/models) lists its parameters, defaults and ranges.

## File formats and compatibility

The package reads every file format the No-Code website reads: model files (`spinoml-model` v1 and v2), scripts (2.x, and the legacy 1.0 pipelines), Fix scripts, model configurations, training configurations, training checkpoints (v1), prediction runs and chart documents (v1). A file of a newer major version than the package knows is refused with `UnsupportedFormatError`: update the package to read it. The website's ZIP downloads are read too: every function that reads one of these files also takes a ZIP the website downloaded (several files as one ZIP, or an element's ZIP) and reads the one file of its kind inside it, and `Dataset.loadZip` reads every table of a ZIP of datasets. The package's version follows semver, independently of the website's; `SpinoML.version` gives the package's and the engine's versions.

## Privacy and offline use

The package makes no network request: no telemetry, no analytics, no licence check. Your data is read from your files and written only to the files you name. It works with the network turned off, and a test of the package checks that nothing tries to reach the network.

## Proving scientific accuracy

The package runs the same engine file and the same code as the No-Code website, whose every computation is compared, number by number, with the library it matches (scikit-learn, SciPy, statsmodels, NumPy, pandas, PyTorch): see [Proving scientific accuracy](https://github.com/vincentspinosa/SpinoML#proving-scientific-accuracy). The parity tests run the same imports, preprocessing steps, trainings, predictions and charts in the browser and in Node.js, and their results must be exactly equal (`npm run sdk:parity` in the repository). The known test failures and harmless test messages are listed in [`tests/KNOWN_FAILURES.md`](https://github.com/vincentspinosa/SpinoML/blob/main/tests/KNOWN_FAILURES.md).

## Licence and credits

[MIT License](LICENSE). Copyright (c) 2026 Vincent Spinosa. Everything you create with SpinoML belongs to you, and you may use it for any purpose, including commercial use.

The package uses [Apache ECharts](https://echarts.apache.org) (Apache License 2.0) to draw the charts, [Papa Parse](https://www.papaparse.com) (MIT) to split CSV files into fields, and [math.js](https://mathjs.org) (Apache License 2.0) to parse formulas; their notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The tutorial dataset is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Feedback and questions: [GitHub issues](https://github.com/vincentspinosa/SpinoML/issues) or [spinoml@proton.me](mailto:spinoml@proton.me).
