SpinoML for Node.js runs the same engine and the same code as the No-Code website, on your machine, from TypeScript or JavaScript. This page walks through one complete project: install the package, prepare a dataset, train a model, use it on new rows, and save what you want to keep.

## 1. Install the package {#step-1}

```bash
npm install spinoml
```

In a new folder, start a project first with `npm init -y`, and set `"type": "module"` in its `package.json`: SpinoML is an ES module. Node.js 22 or later is required (see [Installation & Requirements](#/docs/nodejs/install)).

Save each step's code in one file, `get-started.ts`, and run it with `node get-started.ts` (Node.js 22.18 or later runs TypeScript files directly) or `npx tsx get-started.ts`.

## 2. Load the tutorial dataset {#step-2}

```ts
import { Dataset } from "spinoml/data";

const tutorial_dataset = await Dataset.tutorial();
const dataset = tutorial_dataset.setTarget("diagnosis");
console.log(dataset.n_rows, dataset.n_cols, dataset.target);
```

The tutorial dataset is the **Wisconsin Diagnostic Breast Cancer (WDBC)** data, shipped in the package: 569 breast masses, each described by 30 features computed from a digitized image of a fine-needle aspirate (FNA). The `diagnosis` column says whether the mass is malignant (`M`) or benign (`B`); the first column is an ID. To use your own file, replace `Dataset.tutorial()` with `Dataset.load("your_file.csv")`.

Source: W. Wolberg, O. Mangasarian, N. Street and W. Street, *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine Learning Repository, 1993, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 3. Prepare the data {#step-3}

```ts
import { Dataset, DataScript, type SplitDatasets } from "spinoml/data";

const dataset = (await Dataset.tutorial()).setTarget("diagnosis");
const script = new DataScript("Tutorial");
script.add("drop_column_by_index", { index: 1 }).add("scale_minmax", { columns: { rules: [{ by: "type", types: ["numeric"] }] }, low: 0, high: 1 });
script.output = { mode: "train_val", percentages: [80, 20], stratify_by: null };
const split_datasets = (await script.run(dataset)) as SplitDatasets;
await script.save("tutorial_script.json");
console.log(split_datasets.train.n_rows, split_datasets.validation?.n_rows);
```

The script deletes the ID column (column 1), scales every numeric column from 0 to 1 (a column selector with a type rule), and splits the rows into a training part (80 %) and a validation part (20 %), stratified by the target. The split is made before the steps that learn from the data: the scaling learns its minimum and maximum from the training part only, so nothing about the validation rows leaks into the model. The saved script opens in No-Code's Preprocessing page.

## 4. Train a model {#step-4}

```ts
import { Dataset, DataScript, type SplitDatasets } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = (await Dataset.tutorial()).setTarget("diagnosis");
const script = await DataScript.load("tutorial_script.json");
const split_datasets = (await script.run(dataset)) as SplitDatasets;
const model = new LogisticRegression();
const result = await model.train("diagnosis", split_datasets.train, { validation_data: split_datasets.validation });
console.log(result.summary);
await result.model.save("tutorial_model.json");
await result.saveReport("tutorial_report.html");
```

The training is No-Code's Train a Model: the model is fitted on the training part and scored on the validation part, next to the baseline models. The model file keeps the preprocessing that made its training data, with the values the scaling learned.

## 5. Predict, and draw a chart {#step-5}

```ts
import { Dataset } from "spinoml/data";
import { Model } from "spinoml/models";
import { Chart } from "spinoml/charts";

const new_rows = await Dataset.tutorial();
const trained_model = await Model.load("tutorial_model.json");
const predictions = await trained_model.predict(new_rows, { start: 0, stop: 20 });
console.log(predictions.predictions, predictions.metrics.values);
await predictions.saveCsv("tutorial_predictions.csv");
const confusion_chart = await Chart.create("confusion", { output: predictions });
await confusion_chart.save("tutorial_confusion.svg");
```

The model receives the rows as they were imported: it replays the script's steps itself before predicting. Every file written here (script, model, report, predictions, chart) opens in the No-Code website too.

> [!TIP]
> Each part of the package has its own section in this Documentation, with every function, its parameters and an example: start with [spinoml/data](#/docs/nodejs/data) and [spinoml/models](#/docs/nodejs/models).
