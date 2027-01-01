# Get Started

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Get Started

SpinoML prepares data, trains machine-learning models, measures them, predicts and draws charts, from TypeScript or JavaScript, in your own process. This page walks through one complete project: load a dataset, prepare it, train a model, use it on new rows, and save what you want to keep.

> [!TIP]
> You write code with an AI? Give it the address of [llms.txt](https://spinoml.com/llms.txt). This file leads to the whole Documentation, in small files, and says which ones to read for each task. Once the package is installed, they are also in your project: `node_modules/spinoml/llms.txt`.

### 1. Install the package

```bash
npm install spinoml
```

Node.js 22.12 or later is required (see Installation & Requirements (in this file)). In a new folder, start a project first with `npm init -y`, and set `"type": "module"` in its `package.json`.

Put the code of each step in one file, `get-started.ts`, one step after the other, and run it with `node get-started.ts` (Node.js 22.18 or later runs TypeScript files directly) or `npx tsx get-started.ts`.

### 2. Load a dataset

```ts
import { Dataset } from "spinoml";

const dataset = await Dataset.tutorial();
console.log(dataset.nRows, dataset.columns);
```

A `Dataset` is a table. SpinoML detects the type of each column: number, category, text, date, boolean. To use your own data, replace `Dataset.tutorial()` with `Dataset.load("your_file.csv")` for a CSV file, or `Dataset.fromRows(rows)` for rows you already have in memory.

The tutorial dataset is the Wisconsin Diagnostic Breast Cancer (WDBC) data, shipped in the package: 569 breast masses, each described by 30 features computed from a digitized image of a fine-needle aspirate (FNA). The features describe the cell nuclei in the image: radius, texture, smoothness… The `diagnosis` column says whether the mass is malignant (`M`) or benign (`B`), and the `id` column identifies the patient.

Source: W. Wolberg, O. Mangasarian, N. Street and W. Street, “Breast Cancer Wisconsin (Diagnostic)”, UCI Machine Learning Repository, 1993, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### 3. Say how to prepare the data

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

### 4. Train a model

```ts
import { LogisticRegression } from "spinoml";

const result = await new LogisticRegression().train("diagnosis", dataset, { script });
console.log(result.summary.test);
await result.model.save("model.json");
```

**train** takes the column to predict and the data. It puts 20 % of the rows aside, trains the model on the others, and measures it on the rows it has not seen: these are the metrics of `result.summary.test`, such as the accuracy.

The rows are split before the script runs, so the scaling learns its means from the training rows only. Learning them on every row would let information about the test rows reach the model, and its score would be too good to be true.

`model.json` holds the trained model and its preparation steps, with the values they learned.

### 5. Predict, and draw a chart

```ts
import { Chart, Model } from "spinoml";

const model = await Model.load("model.json");
const newRows = dataset.rows({ start: 0, stop: 3 });
const output = await model.predict(newRows);
console.log(output.predictions, output.classLabels, output.proba);

const chart = await Chart.create("confusion", { result });
await chart.save("confusion.svg");
```

**predict** takes plain objects, such as the rows of a JSON request. Give them as they are: the model removes the `id` and scales the numbers by itself, with the means of the training. Never run the script on new rows: [Give new data as they are](llms/models/predict.md) says why. `output.proba` gives each row's probability for every class, in the order of `output.classLabels`.

The confusion matrix counts the right and the wrong answers on the test rows, for each class.

The examples of the other pages read fictional files. `customers.csv` has one row for each customer: numbers (`age`, `income`, `visits`, `purchases`, `spending`), categories (`city`, `plan`), and `churned`, the column to predict: did the customer leave? In your code, give your own file and the names of its columns.

> [!TIP]
> What to read next: to put this in an application, [Integrate SpinoML in an application](llms/integrate/overview.md). To know more about each step: [Reading files](llms/data/reading.md), [Preparing data for a model](llms/data/scripts.md) and [How a model is measured](llms/models/train.md).

## Installation & Requirements

```bash
npm install spinoml
```

### Requirements

- Node.js 22.12 or later, on Linux, macOS or Windows. Nothing else: the engine is WebAssembly, held in the package, with no native build step.
- `import` and `require` both work: `import { Dataset } from "spinoml"`, or `const { Dataset } = require("spinoml")`. The examples of this Documentation use `import` and `await` at the top of a file: in a project, set `"type": "module"` in `package.json`, or use `.mjs` / `.mts` files.
- TypeScript: the type declarations are included. The examples of this Documentation are TypeScript, and run as JavaScript once their type annotations are removed.

The package runs in Node.js, not in a web page. An application with a web interface calls it from its server: see [Integrate SpinoML in an application](llms/integrate/overview.md).

### The modules

| Import | What it holds |
|---|---|
| `spinoml` | Everything below except the preprocessing functions, plus `SpinoML` and the error classes |
| `spinoml/data` | `Dataset`, `DataScript`, `Data`, `fixData`, printing and profiles |
| `spinoml/preprocessing` | The preprocessing functions, and one sub-module per category (`spinoml/preprocessing/scaling`…) |
| `spinoml/models` | `Model`, the model classes, training, search, trained models and predictions |
| `spinoml/charts` | `Chart`, `listChartKinds` |

Each part loads only what it needs: importing `spinoml/data` loads neither the models nor the charts.

### Optional packages

SVG, CSV, JSON and HTML charts need nothing more. PNG and PDF images need optional packages, installed only if you use them:

```bash
npm install @resvg/resvg-js jpeg-js
```

`@resvg/resvg-js` draws the PNG images. PDF files need both packages. Without them, saving a `.png` or `.pdf` throws `OptionalDependencyError`, which names the package to install.

### Worker threads and memory

Computations run on worker threads, each with its own engine: by default one per processor core, minus one. Your code is never blocked, and several trainings or predictions run at once. `SpinoML.configure({ workers })` sets their number (see [SpinoML](llms/runtime.md)).

The data is kept in memory. With the default settings, count on 25 million values (rows × columns), for example 2.5 million rows and 10 columns. [Speed and memory](llms/integrate/performance.md) says what sets this limit, and how to go further. One training uses one processor core.

### Offline and private

SpinoML makes no network request: no telemetry, no analytics, no licence check. Your data is read from your files or your memory, and written only to the files you name. It works with the network turned off.
