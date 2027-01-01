# SpinoML

**All-in-one ML npm package, with Data preprocessing, Model training & inference, & Visualization.**

12 types of ML models, 54 data operations, 30 metrics and 26 types of charts, in one package for your Node.js applications. Free, open source (MIT) and private: it makes no network request.

```bash
npm install spinoml
```

- **Website:** [spinoml.com](https://spinoml.com)
- **Documentation:** [spinoml.com/#/docs](https://spinoml.com/#/docs) describes every class, function and parameter, with an example for each.
- **Tutorials:** [spinoml.com/#/tutorials](https://spinoml.com/#/tutorials) follows nine projects step by step.
- **For your AI:** give your AI the address [spinoml.com/llms.txt](https://spinoml.com/llms.txt). This file leads to the whole Documentation, in small files, and says which ones to read for each task. They are also in the package: `node_modules/spinoml/llms.txt`.
- **Package:** [npmjs.com/package/spinoml](https://www.npmjs.com/package/spinoml), with its own [README](package/README.md).

## Contents

- [A complete example](#a-complete-example)
- [In your application](#in-your-application)
- [What it contains](#what-it-contains)
- [Proving scientific accuracy](#proving-scientific-accuracy)
- [Privacy](#privacy)
- [Build and test from the sources](#build-and-test-from-the-sources)
- [Feedback](#feedback)
- [Roadmap](#roadmap)
- [Dependencies](#dependencies)
- [Licence](#licence)

## A complete example

Save this file as `example.mjs`, and run it with `node example.mjs` (Node.js 22.12 or later). The dataset is included in the package.

```js
import { Dataset, DataScript, LogisticRegression, Model } from "spinoml";

// 1. Load your data
const patients = await Dataset.tutorial(); // or Dataset.load("patients.csv")

// 2. Prepare it, and train a model
const script = new DataScript()
  .add("drop_columns", { columns: ["id"] })
  .add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
const result = await new LogisticRegression().train("diagnosis", patients, { script });
console.log("Accuracy:", result.summary.test.accuracy.mean?.toFixed(3));

// 3. Save it
await result.model.save("model.json");

// 4. Predict, anywhere in your application: rows in, JSON out
const model = await Model.load("model.json");
const [patient] = patients.rows({ start: 0, stop: 1 });
const answer = await model.predict(patient);
console.log("Diagnosis:", answer.predictions[0]);
```

It prints:

```
Accuracy: 0.991
Diagnosis: M
```

## In your application

SpinoML is a building block: rows go in, JSON comes out, and the interface stays yours.

- **[JSON in, JSON out](https://spinoml.com/#/docs/integrate/json-rows):** `model.predict(rows)` takes the rows of a request as they are, and prepares them as the training did.
- **[Input schema](https://spinoml.com/#/docs/integrate/validation):** every model describes the input it expects, as a JSON Schema: use it to check a request, or to build a form.
- **[Servers](https://spinoml.com/#/docs/integrate/http-api), [Next.js](https://spinoml.com/#/docs/integrate/nextjs) and [Electron](https://spinoml.com/#/docs/integrate/electron):** the computations run on worker threads, so your server keeps answering.
- **[Long trainings](https://spinoml.com/#/docs/integrate/background-jobs):** progress, cancellation, pause and resume.
- **[Bundlers](https://spinoml.com/#/docs/integrate/bundlers):** esbuild, Rollup, webpack and Next.js, with no setting. `import` and `require` both work, and the types are included.

Five small applications are in [`examples/apps`](examples/apps), and the code of the tutorials is in [`examples/tutorials`](examples/tutorials).

## What it contains

### Data preprocessing

**Loading.** CSV, TSV and TXT files, or rows you already have in memory. SpinoML detects the encoding, the separator, the header, the decimal mark, the missing values and the types of the columns. You can set each of them instead. Dates written another way than `2024-12-31` are recognised too: a warning gives the option that reads them. `fixData("input.csv", "output.csv")` repairs a badly written file: a title above the names, rows of different lengths, numbers, units and dates written in several ways. Each repair has a default that you can change ([tutorial](https://spinoml.com/#/tutorials/fix-data)).

**Scripts.** A `DataScript` is a list of steps, saved as JSON and used again on other data. When the data is split, the split happens before any step that learns from the data: the scaling, the imputation and the encoding learn from the training part only.

**The 54 operations:**

| Category | Operations |
|---|---|
| Feature selection (3) | Drop columns · Keep columns · Drop highly correlated features |
| Row selection (4) | Filter rows by a condition · Sample rows · Drop duplicate rows · Sort rows |
| One-hot encoding (1) | One-hot encode |
| Other encodings (4) | Ordinal encode · Group rare categories · Recode / merge categories · Target encode |
| Normalization (1) | Min-max scale |
| Scaling (2) | Standardize (z-score) · Robust scale |
| Transform data (8) | Logarithm · Yeo-Johnson transform · Bin values · Change type · Rename a column · Add a row number · Polynomial and interaction features · Group statistics (per row) |
| Handle missing values (7) | Impute missing values · KNN imputation · Group-wise imputation · Missing-value indicator · Forward fill · Interpolation · Drop rows with missing values |
| Handle outliers (2) | Treat outliers · Remove outlier rows |
| Text (7) | Text match (0/1) · Text length · Extract with a regular expression · Trim / change case · Replace text · Concatenate text columns · Count occurrences |
| Dates & time (6) | Date parts · Date difference · Cyclical encoding · Lag / lead · Difference / % change · Rolling window |
| Combine datasets (2) | Stack datasets (rows) · Join with another dataset |
| Reshape (1) | Group and aggregate |
| Class imbalance (1) | SMOTE over-sampling |
| New column from a formula (1) | New column from a formula |
| Split (4) | Split train / test · Split train / validation / test · Temporal split · Group split |

### Models

| Family | Algorithms |
|---|---|
| Linear models | Linear regression (OLS, with statistical inference) · Ridge · Lasso · Logistic regression (L1, L2, elastic-net or no penalty; multinomial or one-vs-rest) |
| Trees and ensembles | Random forest and gradient boosting (each for regression and classification; Gini, entropy, squared, absolute, Huber and quantile losses) |
| Neural network | Multilayer perceptron (regression and classification) |
| Clustering | K-Means (k-means++ or random initialisation) |
| Anomaly detection | Isolation Forest |
| Calibration | Calibrated classifier (sigmoid or isotonic) around any of the 4 classifiers |

- **Neural network:** any number of layers; 14 activations, 10 optimizers, 8 learning-rate schedules, dropout, batch normalisation, early stopping. A training can be paused, and resumed exactly.
- **Evaluation:** hold-out, k-fold (stratified, repeated, by group), time series, or a separate validation dataset. The scores come with a baseline to compare with.
- **Hyperparameter search:** grid or random, with cross-validation.
- **Results:** plain JSON, CSV, or a complete report in HTML or Markdown.

### Predictions

A trained model keeps its preparation steps, with the values they learned: give it new rows as they are, never prepared. It also tells which rows are outside the data it was trained on. Several models can predict the same rows and be compared with significance tests (McNemar, DeLong, paired t-test, Wilcoxon).

**The 30 metrics:**

| Task | Metrics |
|---|---|
| Regression (7) | Mean absolute error · Mean squared error · Root mean squared error · R² · Median absolute error · Maximum error · Mean absolute percentage error (%) |
| Classification (18) | Accuracy · Balanced accuracy · Precision (class 1) · Precision (macro) · Precision (weighted) · Recall (class 1) · Recall (macro) · Recall (weighted) · F1 (class 1) · F1 (macro) · F1 (weighted) · Matthews correlation · Log loss · Brier score · ROC AUC · Average precision · ROC AUC (one-vs-rest, macro) · Expected calibration error |
| Clustering (3) | Silhouette · Davies–Bouldin · Adjusted Rand index |
| Anomaly detection (2) | ROC AUC (outlier scores) · Share flagged as outliers |

### Charts

Charts are saved as SVG, PNG, PDF, HTML, CSV or JSON, or given as data that you draw in your own page.

**The 26 types of charts:**

| Source | Charts |
|---|---|
| Data (9) | Histogram · Missing values by column · Category counts · Hexagonal binning · Correlation matrix · Line / run-sequence plot · Box plots by group · Scatter with colour, size and trend · Grouped / stacked bars |
| Models (17) | Metrics (train vs test) · Predicted vs actual · Residuals vs fitted · Coefficients (with confidence intervals) · Feature importances · Confusion matrix · ROC curve · Precision–recall curve · Reliability diagram (calibration) · Precision, recall and F1 vs threshold · Training loss curve · Clusters on two columns · Silhouette plot · Anomaly score histogram · Learning curve · Partial dependence and ICE · Elbow |

## Proving scientific accuracy

The numbers of SpinoML must be the numbers you would get from the libraries that researchers already trust. You can check every claim below on your own computer.

**How it is tested.** Every algorithm, operation, metric, chart and supporting computation (279 items) is compared, number by number, with the library it matches: scikit-learn, SciPy, statsmodels, NumPy, pandas or PyTorch. Each comparison gives the same input to SpinoML and to a separate Python script, and checks every value against a tolerance. Each item needs at least 10 cases, edge cases included. Computations that draw random numbers are compared with the reference's own draws, and by statistical tests over many seeds. A test fails when an item has no comparison.

**The results.**

- **279 of 279 items verified**, with 1,156 tests passed, 0 skipped and 0 failed, and 4,843 comparison cases in the last full run (macOS, Apple Silicon).
- **The tests are tested:** we put faults into the code on purpose, one at a time. The comparisons caught 25 of 25. Each one is in [`validation/mutants.json`](validation/mutants.json).
- **The published engine is the tested engine:** `npm run accuracy:platforms` takes the engine out of the built package, compares it byte for byte with the tested one, and checks that its results on your system are the published ones, bit for bit. GitHub does it at every push, on Linux and on Windows.
- **The report**, [`validation/report.html`](validation/report.html), shows every comparison with its largest error. The [Documentation](https://spinoml.com/#/docs/accuracy) has the table of every item, and says where SpinoML differs from a reference on purpose.

**How to reproduce it.** With Node.js 22.12 or later and Python 3.10:

```bash
npm install
python3 -m venv .venv
.venv/bin/python3 -m pip install -r tests/accuracy/requirements.lock   # the pinned reference libraries
npm run asbuild                 # compile the engine
npm run accuracy                # every comparison, then the summary
npm run accuracy:replicate      # your results against the published ones
```

`docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .` makes an image with the same environment.

**What is not compared.** Three libraries do a part of the work: Apache ECharts draws the charts (SpinoML computes their values), Papa Parse splits a text file into fields (SpinoML gives them their types), and math.js reads the text of a formula (SpinoML computes it).

## Privacy

Every computation runs in your own process, on your own machine. The package has no telemetry, no analytics, no account and no licence check. [A test](package/tests/no-network.test.ts) blocks the network, runs the package, and checks that it never tries to use it.

## Build and test from the sources

You need Node.js 22.12 or later.

```bash
npm install
npm run asbuild                 # compile the engine (build/spinoml-engine.wasm)
npm run package:build           # build the npm package (package/dist)
npm run build                   # build the website (dist/index.html, one file)

npm test                        # unit, scientific and package tests
npm run package:test            # the package's tests only
npm run test:site               # the website, in Chromium
npm run docs:charts             # the pictures of the chart pages, after npm run package:build
npm run test:tutorials          # the tutorials, with the packed package
npm run test:apps               # the example applications, with the packed package
npm run check:unused            # files, texts and styles that nothing uses
```

The accuracy tests can also run one part at a time:

```bash
npm run accuracy -- --engine preprocessing            # preprocessing, models, predictions or visualization
npm run accuracy -- --engine models --component mlp   # one model, or one category of operations
npm run accuracy -- --golden                          # the recorded outputs of Python, where they exist
npm run accuracy:platforms                            # the engine of the built package, on this system
npm run accuracy:mutants                              # faults that the comparisons must catch
npm run accuracy:report                               # validation/report.html
```

| Folder | Content |
|---|---|
| `engines/assembly` | The engine: AssemblyScript, compiled to WebAssembly |
| `src` | The scientific code around the engine |
| `package` | The npm package |
| `website` | The landing page, the Documentation, the Tutorials and the legal pages |
| `examples` | The code of the tutorials, and small applications |
| `tests`, `validation` | The tests, and the results of the accuracy tests |

## Feedback

Feedback on how to improve SpinoML is very welcome: if the problem you need to solve requires new types of plots, ML models, metrics or data operations, please send us an email at [spinoml@proton.me](mailto:spinoml@proton.me).

And in the regrettable case where you would discover a bug / an error in SpinoML, please open an issue on the [repository](https://github.com/vincentspinosa/SpinoML/issues).

What changed in each version is in the [changelog](CHANGELOG.md).

## Roadmap

What users ask for is done along with these. Our main goal is to implement not our ideas, but what we know is useful to our users.

1. **Breaking free from the memory limits.** Today, count on 25 million values with the default settings (2.5 million rows and 10 columns, for example), files of 512 MB, and 4 GB for each training, the limit of WebAssembly. Going further is our first priority.
2. **Integrate Computer Vision foundation models.** Tell us which ones would be of most use to you ;)
3. **Additional software capabilities.** New ML models, optimizers, types of charts, support for new file types, …

## Dependencies

**Installed with the package**

| Library | Version | What it does |
|---|---|---|
| [Apache ECharts](https://echarts.apache.org) | 6.1.0 | Draws the charts |
| [Papa Parse](https://www.papaparse.com) | 5.7.2 | Splits text files into fields |
| [@resvg/resvg-js](https://github.com/yisibl/resvg-js) (optional) | any (tested with 2.6.2) | PNG and PDF charts |
| [jpeg-js](https://github.com/jpeg-js/jpeg-js) (optional) | any (tested with 0.4.4) | PDF charts |

The formula parser of [math.js](https://mathjs.org) 15.3.0 is included in the package. The notices are in [`package/THIRD_PARTY_NOTICES.md`](package/THIRD_PARTY_NOTICES.md).

**Used to build and test**

| Tool | Version | What it does |
|---|---|---|
| [AssemblyScript](https://www.assemblyscript.org) | 0.28.21 | Compiles the engine to WebAssembly |
| [TypeScript](https://www.typescriptlang.org) | 5.9.3 | Checks the types |
| [esbuild](https://esbuild.github.io) | 0.28.2 | Builds the package and the website |
| [Preact](https://preactjs.com) · [@preact/signals](https://github.com/preactjs/signals) | 11.3.0 · 2.12.0 | The website's pages |
| [Vitest](https://vitest.dev) · [jsdom](https://github.com/jsdom/jsdom) | 5.1.2 · 25.0.1 | Unit, scientific and package tests |
| [Playwright](https://playwright.dev) | 1.66.0 | Tests of the website in a real browser |
| NumPy, SciPy, scikit-learn, statsmodels, pandas, PyTorch… | see [`requirements.lock`](tests/accuracy/requirements.lock) | The references of the accuracy tests |

## Licence

[MIT License](LICENSE). Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, charts, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, distribute and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty.

The dataset included in the package is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
