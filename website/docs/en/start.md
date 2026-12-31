SpinoML prepares data, trains machine-learning models, measures them, predicts and draws charts, from TypeScript or JavaScript, in your own process. This page walks through one complete project: load a dataset, prepare it, train a model, use it on new rows, and save what you want to keep.

> [!TIP]
> You write code with an AI? Give it the address of [llms.txt](https://spinoml.com/llms.txt). This file leads to the whole Documentation, in small files, and says which ones to read for each task. Once the package is installed, they are also in your project: `node_modules/spinoml/llms.txt`.

## 1. Install the package {#step-1}

```bash
npm install spinoml
```

Node.js 22.12 or later is required (see [Installation & Requirements](#/docs/install)). In a new folder, start a project first with `npm init -y`, and set `"type": "module"` in its `package.json`.

Put the code of each step in one file, `get-started.ts`, one step after the other, and run it with `node get-started.ts` (Node.js 22.18 or later runs TypeScript files directly) or `npx tsx get-started.ts`.

## 2. Load a dataset {#step-2}

```ts
import { Dataset } from "spinoml";

const dataset = await Dataset.tutorial();
console.log(dataset.nRows, dataset.columns);
```

A `Dataset` is a table. SpinoML detects the type of each column: number, category, text, date, boolean. To use your own data, replace `Dataset.tutorial()` with `Dataset.load("your_file.csv")` for a CSV file, or `Dataset.fromRows(rows)` for rows you already have in memory.

The tutorial dataset is the Wisconsin Diagnostic Breast Cancer (WDBC) data, shipped in the package: 569 breast masses, each described by 30 features computed from a digitized image of a fine-needle aspirate (FNA). The features describe the cell nuclei in the image: radius, texture, smoothness… The `diagnosis` column says whether the mass is malignant (`M`) or benign (`B`), and the `id` column identifies the patient.

Source: W. Wolberg, O. Mangasarian, N. Street and W. Street, “Breast Cancer Wisconsin (Diagnostic)”, UCI Machine Learning Repository, 1993, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 3. Say how to prepare the data {#step-3}

```ts
import { DataScript } from "spinoml";

const script = new DataScript("Get started")
  .add("drop_columns", { columns: ["id"] })
  .add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
```

A `DataScript` is a list of preparation steps. This one has two:

- Remove the `id` column. An identifier says nothing about the diagnosis, and a model could learn it by heart.
- Scale every numeric column, to a mean of 0 and a standard deviation of 1. The features have very different sizes (an area is in the hundreds, a smoothness is below 1), and without scaling, the largest ones would count the most.

Nothing runs yet: the training applies the script.

## 4. Train a model {#step-4}

```ts
import { LogisticRegression } from "spinoml";

const result = await new LogisticRegression().train("diagnosis", dataset, { script });
console.log(result.summary.test);
await result.model.save("model.json");
```

**train** takes the column to predict and the data. It puts 20 % of the rows aside, trains the model on the others, and measures it on the rows it has not seen: these are the metrics of `result.summary.test`, such as the accuracy.

The rows are split before the script runs, so the scaling learns its means from the training rows only. Learning them on every row would let information about the test rows reach the model, and its score would be too good to be true.

`model.json` holds the trained model and its preparation steps, with the values they learned.

## 5. Predict, and draw a chart {#step-5}

```ts
import { Chart, Model } from "spinoml";

const model = await Model.load("model.json");
const newRows = dataset.rows({ start: 0, stop: 3 });
const output = await model.predict(newRows);
console.log(output.predictions, output.classLabels, output.proba);

const chart = await Chart.create("confusion", { result });
await chart.save("confusion.svg");
```

**predict** takes plain objects, such as the rows of a JSON request. Give them as they are: the model removes the `id` and scales the numbers by itself, with the means of the training. Never run the script on new rows: [Give new data as they are](#/docs/models/predictions#what-to-give) says why. `output.proba` gives each row's probability for every class, in the order of `output.classLabels`.

The confusion matrix counts the right and the wrong answers on the test rows, for each class.

The examples of the other pages read fictional files. `customers.csv` has one row for each customer: numbers (`age`, `income`, `visits`, `purchases`, `spending`), categories (`city`, `plan`), and `churned`, the column to predict: did the customer leave? In your code, give your own file and the names of its columns.

> [!TIP]
> What to read next: to put this in an application, [Integrate SpinoML in an application](#/docs/integrate). To know more about each step: [Reading files](#/docs/data/files), [Preparing data for a model](#/docs/data/preparation) and [How a model is measured](#/docs/models/evaluation).
