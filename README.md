# SpinoML

**SpinoML provides both a No-Code software and a NodeJS package for machine-learning research, while being free, open-source, and enabling full & absolute user data privacy.**

- **SpinoML No-Code** runs entirely in your web browser, on [our website](https://spinoml.com) or from one file on your computer (see [Launching SpinoML No-Code](#launching-spinoml-no-code)).
- **SpinoML NodeJS** is the npm package [`spinoml`](https://www.npmjs.com/package/spinoml): the same engine and the same code, from TypeScript or JavaScript, in Node.js (see [Installing SpinoML NodeJS](#installing-spinoml-nodejs)).

Both the NodeJS and No-Code implementations offer:

- **Data preprocessing:** full preprocessing of CSV, TSV and TXT data, with 108 operations in 17 categories (one or several datasets per script), built into reusable scripts.
- **Models:** full configuration of 24 machine-learning algorithms (regression, classification, clustering, anomaly detection and dimensionality reduction), with every parameter of the reference libraries.
- **Evaluation:** 69 metrics to analyse model outputs, and statistical comparisons of several models' performance on the same task.
- **Visualization:** 54 types of plots (52 in the npm package, which leaves out the two charts of the older Train page), exported as SVG, PNG or PDF for publication.
- **Your files, your work:** SpinoML No-Code keeps nothing after you close the tab. Everything you create (processed datasets, scripts, models, training configurations, trained models, predictions and plots) has a **Download** button where it is made, with file names that say what each file is, and can be uploaded again later to continue your research: files replace user accounts (see [below](#replacing-the-need-for-user-accounts)). SpinoML NodeJS writes the same files to the paths you choose: a file made with one opens in the other.
- **Privacy:** your data stays private, whether you use SpinoML on your computer, with our npm package, or by using our No-Code software locally, or on [our website](https://spinoml.com). There is no back end, no server, no analytics and no request to third parties. **Not one single HTTP or external request is made after the page has loaded, or the npm package downloaded.**

Licence: [MIT License](LICENSE), for the No-Code software and the npm package alike. Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, plots, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, merge, publish, distribute, sublicense and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty.

## Contents

- [Proving scientific accuracy](#proving-scientific-accuracy)
- [Launching SpinoML No-Code](#launching-spinoml-no-code)
  - [Local](#local)
  - [Cloud](#cloud)
- [Installing SpinoML NodeJS](#installing-spinoml-nodejs)
- [The four engines](#the-four-engines)
  - [Data preprocessing](#1-data-preprocessing)
  - [Model creation and training](#2-model-creation-and-training)
  - [Predictions](#3-predictions)
  - [Visualization](#4-visualization)
- [Tests](#tests)
- [Replacing the need for user accounts](#replacing-the-need-for-user-accounts)
- [Feedback](#feedback)
- [Roadmap](#roadmap)
- [Dependencies](#dependencies)

## Proving scientific accuracy

SpinoML is a research tool, so its numbers must be the numbers researchers would get from the libraries they already trust. Every claim below can be checked on your own computer.

**How accuracy is tested.** Every algorithm, preprocessing operation, metric, chart and supporting computation (425 items) is compared number by number with the library it matches: scikit-learn, SciPy, statsmodels, NumPy, pandas or PyTorch. Each comparison runs the same input through SpinoML's engine and through a standalone Python reference script, and checks every value against a tolerance. Each item needs at least 10 distinct cases, edge cases included, and batches of random inputs for closed-form computations. Computations that use SpinoML's own random number generator (xoshiro256\*\*) are proven with the reference's randomness injected, and by statistical equivalence over many seeds. A gate test fails when an item ships without a comparison.

**How to reproduce it.** With Node.js 22 and Python 3:

```bash
npm install
python3 -m pip install -r tests/accuracy/requirements.lock   # the pinned reference libraries
npm run asbuild                                               # compile the engine
npm run accuracy                                              # every comparison, then the summary, the matrix and the gate
npm run accuracy:replicate                                    # your results against the published ones
```

The Docker image gives the same environment without installing Python packages: `docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .`. The reference datasets are hashed and the Python environment is pinned. Every command is listed in [Tests](#tests).

**The proof.**

- **425 of 425 items verified**, with 2,052 tests passed, 4 skipped and 1 failed, and 7,976 comparison cases in the last full run (macOS, Apple Silicon). The one failure is a check that regenerates the reference datasets: it fails only on Apple Silicon, it changes no result, and it is explained in [`tests/KNOWN_FAILURES.md`](tests/KNOWN_FAILURES.md).
- **The tests are tested:** deliberate faults are put into the code one at a time (an off-by-one, n instead of n − 1, a sign, a lost tie-break…), and the comparisons caught 25 of 25 (one more mutant has no observable effect and is documented) ([`validation/mutants.json`](validation/mutants.json)).
- **The shipped file is the tested code:** the engine embedded in `dist/index.html` is checked byte for byte against the tested engine, and must give bit-identical results in Chromium, Firefox, WebKit and Node; the CI (`.github/workflows/accuracy.yml`) checks this on Linux, macOS and Windows.
- **The npm package gives the same results:** it ships the same engine and runs the same code, and the parity tests run the same imports, preprocessing steps, trainings, predictions and charts in the browser and in Node.js, whose results must be exactly equal (`npm run sdk:parity`, see [Tests](#tests)).
- **The accuracy report**, [`validation/report.html`](validation/report.html), shows every comparison case with its largest error, the statistical checks, the documented divergences and the environment. The traceability matrix is [`validation/matrix.md`](validation/matrix.md).

The [Documentation's *Proof of scientific accuracy*](https://spinoml.com/#/docs/nocode/accuracy) shows the same proof with the table of every item. Where SpinoML deliberately differs from a reference, for example its own reproducible random number generator, the difference is documented on the item's page.

**What libraries compute without our tests.** Three libraries do work that the comparisons do not test number by number:

- **Apache ECharts** draws the charts: the values each chart draws are computed by SpinoML's engine and tested, the drawing itself is ECharts'.
- **Papa Parse** splits a text file into fields (separator detection and quoting); typing the fields (numbers, dates, missing values) is SpinoML's and tested.
- **math.js** parses the expressions of *New column from a formula*; the computation itself runs in SpinoML's engine and is tested.

## Launching SpinoML No-Code

SpinoML No-Code can be used, to your liking, on your local computer, or the cloud solution of your choice, for increased computing power.

### Local

SpinoML No-Code is one self-contained HTML file, `dist/index.html`. It holds the interface, the computation engine (WebAssembly), the documentation and a tutorial dataset.

**Build it from source.** `dist/` is produced by the build and is not stored in the repository. You need Node.js 22 or later. The toolchain is pinned in `package-lock.json`.

```bash
npm ci               # install the pinned dependencies
npm run asbuild      # compile the engine (AssemblyScript → build/spinoml-engine.wasm)
npm run build        # write the self-contained dist/index.html
```

**Open it.** Either open `dist/index.html` in your browser (double-click it), or serve its folder:

```bash
python3 -m http.server 8000    # in the dist folder
# then open http://localhost:8000
```

The commands that run the tests are in [Tests](#tests).

Any recent version of Chrome, Edge, Firefox or Safari works, with WebAssembly enabled. Once the page is open, SpinoML No-Code makes no network request: it works the same with the internet turned off. More in the [Documentation (*Local Usage*)](https://spinoml.com/#/docs/nocode/local).

### Cloud

To use the computing power of a cloud machine, the browser must run **on that machine**, and your computer only displays a mirror of its screen:

1. Create a virtual machine with a desktop (Linux or Windows) at the cloud provider of your choice.
2. Install a recent browser on it (Chrome, Edge or Firefox).
3. Connect to its desktop with a remote desktop tool (the provider's own, RDP, or open-source tools such as xrdp, VNC or Apache Guacamole), over an encrypted connection.
4. Open SpinoML No-Code in the VM's browser ([spinoml.com](https://spinoml.com) or the `index.html` you built), and copy your datasets to the VM.

Every computation then runs on the VM. The same method works with a powerful machine of your own, such as a workstation or a server with a desktop: run the browser on it and connect to its desktop. Your data is stored on the VM, under your cloud provider's terms; SpinoML still sends nothing anywhere. Today a browser tab is limited to 4 GB of WebAssembly memory and SpinoML computes on one core at a time: a larger VM is faster than a laptop and keeps your computer free, but does not yet handle much larger datasets. Using the full power of the machine is the first priority of the [Roadmap](#roadmap). More in the [Documentation (*Cloud Usage*)](https://spinoml.com/#/docs/nocode/cloud).

With SpinoML NodeJS, the VM needs no desktop: install Node.js and the npm package on it, and run your scripts over SSH (see [Installing SpinoML NodeJS](#installing-spinoml-nodejs)). The package runs several trainings at once, one per processor core, but one engine is still limited to 4 GB of memory.

## Installing SpinoML NodeJS

**Requirements:** Node.js 22 or later, on Linux, macOS or Windows. The package is an ES module (`import`, not `require()`) and includes its TypeScript types. Its dependencies (Apache ECharts, math.js and Papa Parse) are installed with it.

```bash
npm install spinoml
```

The package is on npm: [npmjs.com/package/spinoml](https://www.npmjs.com/package/spinoml). PNG and PDF charts need two optional packages, installed only if you use them: `npm install @resvg/resvg-js jpeg-js` (`@resvg/resvg-js` for PNG and PDF, `jpeg-js` for PDF).

```ts
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const result = await new LogisticRegression().train("churned", dataset);
console.log(result.summary);
await result.model.save("churn_model.json");
```

The package also installs the `spinoml` command, to run, fix, print, profile, train, predict and chart from a terminal (`npx spinoml --help`). Everything is described in the package's [README](sdk/node/README.md) and in the [NodeJS Documentation](https://spinoml.com/#/docs/nodejs), which documents every module, class, function and parameter with an example.

## The four engines

SpinoML is organised in four engines: **Data preprocessing**, **Model creation and training**, **Predictions** and **Visualization**. This README gives an overview of what each one can do. For complete explanations (every parameter, its default and range, formulas, and the reference implementation each computation matches), please read the **[Documentation](https://spinoml.com/#/docs/nocode)**, built into the app (header → *Documentation*) and available offline.

The same four engines are in the npm package: `spinoml/data` and `spinoml/preprocessing` (Data preprocessing), `spinoml/models` (Model creation and training, and Predictions) and `spinoml/charts` (Visualization). The pages below name the No-Code views; the [NodeJS Documentation](https://spinoml.com/#/docs/nodejs) gives the package's equivalent of each.

### 1. Data preprocessing

**Import.** CSV, TSV and TXT files (and other delimited text). SpinoML detects the encoding (UTF-8, UTF-16, Windows-1252, ISO-8859-1), the separator, the header, the decimal mark and thousands separator, missing-value tokens, date formats and column types. It reports what it found (likely ID columns, duplicate or empty headers, ragged rows, ambiguous formats), and handles CSV edge cases such as trailing separators, comment lines, Excel's `sep=` line and quoted line breaks.

**Script Builder.** Preprocessing is a script: an ordered list of steps that you build, reorder (with undo and redo), run, save, download as JSON, and run again on other files. Every step is checked against the columns it receives before anything runs. A script can also be exported as equivalent Python (pandas) code.

**Splits without leakage.** The download section produces the full dataset, or train / test, train / validation or train / validation / test parts, optionally stratified and seeded. The split happens before any step that learns from the data, so scalers, imputers and encoders learn from the training part only.

**The 108 operations**, by category:

| Category | Operations |
|---|---|
| Delete ID column (1) | Delete ID column |
| Feature selection (9) | Drop columns · Keep columns · Drop low-variance features · Drop highly correlated features · Univariate selection · Recursive feature elimination · Recursive feature elimination with cross-validation · Sequential feature selection · Select features from a model |
| Row selection (8) | Filter rows by a condition · Sample rows · Drop duplicate rows · Sort rows · Keep rows by position · Top / bottom N rows · Flag duplicate rows · Explode to rows |
| One-hot encoding (1) | One-hot encode |
| Other encodings (6) | Ordinal encode · Frequency / count encode · Group rare categories · Recode / merge categories · Target encode · Multi-label one-hot |
| Normalization (2) | Min-max scale · Normalize rows |
| Scaling (5) | Standardize (z-score) · Robust scale · Max-abs scale · Decimal scaling · Pareto scaling |
| Transform data (22) | Math operations · Logarithm · Power / square root · Box-Cox transform · Yeo-Johnson transform · Quantile transform · Rank · Bin values · Binarize · Clip to bounds · Round · Change type · Rename a column · Add a row number · Polynomial and interaction features · Row aggregate · Vector operation between column groups · PCA components · Group statistics (per row) · Replace values · Reorder columns · Row number within group |
| Handle missing values (9) | Impute missing values · KNN imputation · Iterative (MICE) imputation · Group-wise imputation · Missing-value indicator · Forward fill · Backward fill · Interpolation · Drop rows with missing values |
| Handle outliers (4) | Treat outliers · Remove outlier rows · Multivariate outliers (flag / score) · Remove multivariate outlier rows |
| Text (12) | Text match (0/1) · Text length · Split and take a part · Extract with a regular expression · Trim / change case · Replace text · Concatenate text columns · Pad text · Substring by position · Count occurrences · Split into columns · Normalize text / remove accents |
| Dates & time (11) | Date parts · Date difference · Cyclical encoding · Lag / lead · Difference / % change · Rolling window · Cumulative statistic · Exponentially weighted mean · Truncate dates · Shift dates · Date to text |
| Combine datasets (6) | Stack datasets (rows) · Join with another dataset · Add columns side by side · Row set operation · Nearest-key join · Fill missing values from another dataset |
| Reshape (4) | Group and aggregate · Pivot to wide · Melt to long · Transpose |
| Class imbalance (3) | Random under-sampling · Random over-sampling · SMOTE over-sampling |
| New column from a formula (1) | New column from a formula |
| Split (4) | Split train / test · Split train / validation / test · Temporal split · Group split |

### 2. Model creation and training

**Tasks.** Regression, binary and multiclass classification, clustering, anomaly detection and dimensionality reduction. The task follows the answer to *What do you want to predict?* when the model is created; without one, it is proposed from the target column and can be changed.

**The 24 algorithms**, each with the parameters, defaults and ranges of its reference library:

| Family | Algorithms |
|---|---|
| Linear models | Linear regression (OLS, with statistical inference) · Ridge · Lasso · Elastic Net · Logistic regression (L1, L2, elastic-net or no penalty; multinomial or one-vs-rest) |
| Support vector machines | Support vector classifier and regression (linear, RBF, polynomial and sigmoid kernels; one-vs-rest or one-vs-one) |
| Neighbours and Bayes | k-nearest neighbours (regression and classification; 5 distance metrics; brute force, k-d tree or ball tree) · Gaussian naive Bayes |
| Trees and ensembles | Decision tree, random forest and gradient boosting (each for regression and classification; Gini, entropy, squared, absolute, Huber and quantile losses) |
| Neural network | Multilayer perceptron (regression and classification) |
| Clustering | K-Means (k-means++ or random initialisation) · DBSCAN · Agglomerative clustering (Ward, complete, average, single linkage) · Gaussian mixture (full, tied, diagonal, spherical covariance) |
| Anomaly detection | Isolation Forest |
| Dimensionality reduction | Principal component analysis (including Minka's MLE for the number of components) |
| Calibration | Calibrated classifier (sigmoid or isotonic) around any of 8 classifiers |

The **multilayer perceptron** is fully configurable: any number of layers and units; 14 activations (ReLU, Leaky ReLU, ELU, GELU, SELU, SiLU, Mish, Softplus, Hardswish, Hardtanh, Softsign, tanh, sigmoid, linear); 8 weight initialisations (He, Glorot and LeCun, normal and uniform, and PyTorch's default); 10 optimizers (Adam, AdamW, NAdam, RAdam, Adamax, SGD with momentum, RMSprop, Adagrad, Adadelta, L-BFGS); 6 regression losses (MSE, MAE, Huber, Poisson, pinball, log-cosh) and 2 classification losses (cross-entropy, focal); 8 learning-rate schedules; dropout, batch normalisation, L1 / L2 penalties, early stopping and class weights. A training can be **paused and resumed** exactly, even after closing the tab.

**Evaluation protocols.** Hold-out; k-fold, stratified, repeated and group k-fold; leave-one-out and leave-p-groups-out; temporal hold-out and time-series cross-validation; train / validation / test; or a separate validation dataset. Scores come with confidence intervals and a baseline model for comparison.

**Hyperparameter search.** Grid search or random search with cross-validation; the best configuration can be saved.

**Outputs.** The fitted model and its weights (JSON, with its fitted preprocessing), the predictions (CSV), the outputs file that Visualization can draw, the metrics (CSV and JSON report), and a full report in HTML or Markdown. Linear models can also be exported as a payload for ONNX / skops / joblib converters.

### 3. Predictions

**Use trained models on new data.** Load any number of models: trained in the session, or from trained model files (several at once). Every model is checked against the new rows (columns and types). A model trained on data made in Preprocessing keeps that preprocessing, with the values it learned: it is replayed once on new data as imported, and not on data already preprocessed, and the rows outside the training data are flagged (feature range and Mahalanobis distance). For binary classification, the probability threshold can be set per model. All the models run on the same rows as one job.

**Compare models.** With the target in the data, the metrics of every model are shown side by side, and every pair of models is compared with significance tests on the same rows: McNemar's test and DeLong's test for classification, the paired t-test and the Wilcoxon signed-rank test on absolute errors for regression. Models that cannot be compared (different targets, classes or rows) are not, and the reason is given. The models can be sorted by any metric, best first (highest or lowest value as the metric requires), with their rank.

**Outputs.** Each model's predictions download as CSV, and its outputs on the new rows can be sent to Visualization or downloaded as a JSON file that Visualization opens again.

**The 69 metrics** used to analyse model outputs:

| Task | Metrics |
|---|---|
| Regression (23) | Mean absolute error · Mean squared error · Root mean squared error · R² · Adjusted R² · Explained variance · Median absolute error · Maximum error · Mean absolute percentage error (%) · Weighted absolute percentage error · Mean squared log error · Root mean squared log error · Mean Poisson deviance · Mean Gamma deviance · Mean Tweedie deviance · Mean pinball loss · D² absolute error · D² pinball · D² Tweedie · Pearson r (y, ŷ) · Spearman ρ (y, ŷ) · Interval coverage · Mean interval width |
| Classification (33) | Accuracy · Balanced accuracy · Precision (class 1) · Precision (macro) · Precision (weighted) · Precision (micro) · Recall (class 1) · Recall (macro) · Recall (weighted) · Recall (micro) · F1 (class 1) · F1 (macro) · F1 (weighted) · F1 (micro) · Specificity (class 0 recall) · Matthews correlation · Cohen's κ · Quadratic weighted κ · Jaccard (class 1) · Log loss · Brier score · ROC AUC · Average precision · ROC AUC (one-vs-rest, macro) · ROC AUC (one-vs-rest, weighted) · ROC AUC (one-vs-one, macro) · ROC AUC (one-vs-one, weighted) · Average precision (one-vs-rest, macro) · Average precision (one-vs-rest, weighted) · Average precision (one-vs-rest, micro) · Top-k accuracy · Expected calibration error · Maximum calibration error |
| Clustering (10) | Silhouette · Calinski–Harabasz · Davies–Bouldin · Adjusted Rand index · Adjusted mutual information · Normalized mutual information · Homogeneity · Completeness · V-measure · Fowlkes–Mallows |
| Anomaly detection (3) | ROC AUC (outlier scores) · Average precision (outlier scores) · Share flagged as outliers |

Metrics come with bootstrap or Wilson confidence intervals where they apply.

### 4. Visualization

**Sources.** Any dataset of the session, in any of its versions (so a chart can be drawn before and after a preprocessing step), a model trained in the session, or model outputs (of a training or of predictions, sent from Predictions or uploaded from a file). A CSV dataset can also be uploaded straight into Visualization. Charts can be grouped by a column and split into facets.

**Exports.** SVG, PNG (150, 300 or 600 dpi) and PDF at a chosen size in millimetres, plus the drawn values as CSV. Every exported image carries the chart's definition, so it can be opened again in SpinoML as an editable chart. All plots can be downloaded at once, as one ZIP or one by one.

**The 54 types of plots:**

| Source | Charts |
|---|---|
| Data (24) | Histogram · Box plot · Missing values by column · Scatter · Category counts · Empirical CDF · Normal Q-Q plot · Violin plot · Hexagonal binning · Dendrogram (data) · Correlation matrix · Density (KDE) · Strip / swarm plot · Line / run-sequence plot · Box plots by group · Means with confidence intervals · Scatter with colour, size and trend · 2-D histogram / density · Grouped / stacked bars · Contingency table heatmap · Parallel coordinates · Pair plot · Missing-value matrix · k-distance plot (DBSCAN ε) |
| Models (30) | Residuals vs a feature · Metrics (train vs test) · Predicted vs actual · Residuals vs fitted · Residual normal Q–Q · Residual histogram · Scale–location · Residuals vs leverage (Cook's distance) · Coefficients (with confidence intervals) · Feature importances · Confusion matrix · ROC curve · Precision–recall curve · Reliability diagram (calibration) · Predicted probability by true class · Precision, recall and F1 vs threshold · Metric across CV folds · Training loss curve · Scree plot · PCA biplot · Clusters on two columns · Silhouette plot · Anomaly score histogram · Boosting curve (score per stage) · Learning curve · Validation curve · Regularization path · Partial dependence and ICE · Elbow / BIC against k · Dendrogram of the trained model |

## Tests

```bash
npm test                   # every unit and scientific test (Vitest)
npm run test:e2e           # end-to-end tests in Chromium, on the built file (Playwright)

# SpinoML NodeJS (the npm package, in sdk/node)
npm run sdk:gen -- --check # the generated classes, functions and Documentation data are up to date
npm run sdk:build          # build the package (sdk/node/dist)
npm run sdk:test           # the package's tests
npm run sdk:parity         # the package against the No-Code code: the same results, exactly

# Scientific accuracy: comparisons with reference libraries, recorded per item
npm run accuracy                                                   # everything, then the summary, the traceability matrix and the gate
npm run accuracy -- --engine preprocessing                         # one engine: preprocessing | models | predictions | visualization
npm run accuracy -- --engine preprocessing --component normalization   # one category (or one operation: scale_minmax)
npm run accuracy -- --engine models --component mlp                # one model (or an annex component: prng, mlp-optimizer…)
npm run accuracy -- --test preprocessing/normalization/scale_minmax.test.ts -t "fuzz"   # one test
npm run accuracy -- --golden                                       # migrated suites: recorded reference outputs instead of Python (see below)
npm run accuracy:mutants                                           # testing the tests: deliberate faults that the comparisons must catch
npm run accuracy:browsers                                          # the engine shipped in dist/index.html, bit for bit, in Chromium, Firefox and WebKit
npm run accuracy:report                                            # validation/report.html (add -- --pdf for report.pdf)
npm run accuracy:replicate                                         # your results against the published ones (validation/replication.json)
```

The accuracy tests compare SpinoML with Python reference libraries. They need Python 3 with the exact packages of `tests/accuracy/requirements.lock` (NumPy, SciPy, scikit-learn, statsmodels, pandas, matplotlib, seaborn, PyTorch): `python3 -m pip install -r tests/accuracy/requirements.lock`, or use the Docker image (`docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .`). A test whose reference library is missing is reported as such, not as a failure. The suites that call their Python reference scripts through `tests/accuracy/py-ref.ts` also keep the reference outputs in `tests/accuracy/golden/`: without Python they fall back to them, `--golden` uses only them, and `--write-golden` re-records them. The results are in `validation/summary.json` and `validation/matrix.md`. The known test failures and harmless test messages (for example, one corpus check that fails on Apple Silicon) are listed in [`tests/KNOWN_FAILURES.md`](tests/KNOWN_FAILURES.md).

## Replacing the need for user accounts

SpinoML No-Code has no accounts and no server, and keeps nothing after you close the tab: files take the place of an account. (SpinoML NodeJS writes and reads the same files, at the paths you choose.)

- **Downloads:** every created thing (a processed dataset, a script, a model, a training configuration, a trained model, predictions, a plot) is downloaded where it is made, as `spinoml_<type>_<dataset>_<detail>_<date-time>`. Closing the tab while something is not downloaded asks for confirmation first.
- **Uploads:** each downloaded file (a script, a model, a training configuration, a paused training's checkpoint, trained models, model outputs, a plot image, a script run's ZIP…) opens again on its page, in any browser, on any computer.
- **Remembered values:** every form starts from the values you used last time; *Reset to default*, on top of the form, goes back to SpinoML's values.
- **Several files at once** download as one ZIP or one by one, as you choose each time.

More in the [Documentation's *Replacing the need for user accounts*](https://spinoml.com/#/docs/nocode/accounts).

## Feedback

Feedback on how to improve SpinoML is very welcome: changes to the interface, or new capabilities such as support for new file types, new types of plots, new ML models, new metrics or preprocessing operations. Please open an issue on the [repository](https://github.com/vincentspinosa/SpinoML/issues), or write to [spinoml@proton.me](mailto:spinoml@proton.me).

## Roadmap

User feedback asking for new features will be implemented concurrently with the Roadmap features. Our main goal is, and will always be, to implement not our ideas, but what we know is useful to our users.

1. **Breaking free from the limits of WebAssembly.** WebAssembly is fast, but its memory size is limited to 4GB. This will be resolved soon.
2. **Once the limit on memory size is removed: integrate Computer Vision foundation models.** And users are very welcome to tell us which models would be of most use to them ;)
3. **Additional software capabilities.** New ML models, optimizers, types of plots and graphs, support for new file types, …

## Dependencies

Everything below is bundled into `dist/index.html` at build time or used only to build and test it; nothing is loaded from the network when the app runs. The npm package's own dependencies are listed after.

**In the app**

| Library | Version | What we use it for |
|---|---|---|
| [AssemblyScript](https://www.assemblyscript.org) | 0.28.21 | Language of the computation engine, compiled to WebAssembly: every numerical computation (models, preprocessing, metrics, statistics) |
| [Preact](https://preactjs.com) | 11.3.0 | The user interface (components) |
| [@preact/signals](https://github.com/preactjs/signals) | 2.12.0 | The interface's state |
| [Apache ECharts](https://echarts.apache.org) | 6.1.0 | Drawing the charts, on screen and as SVG for export |
| [Papa Parse](https://www.papaparse.com) | 5.7.2 | Reading CSV files (separator detection and parsing) |
| [math.js](https://mathjs.org) | 15.3.0 | Parsing the expressions of "New column from a formula" (the computation itself runs in the engine) |

**To build and test**

| Tool | Version | What we use it for |
|---|---|---|
| [TypeScript](https://www.typescriptlang.org) | 5.9.3 | Language of the app, type checking |
| [esbuild](https://esbuild.github.io) | 0.28.2 | Bundling the app, the engine and the worker into one HTML file |
| [Vitest](https://vitest.dev) | 5.1.2 | Unit and scientific tests |
| [Playwright](https://playwright.dev) | 1.66.0 | End-to-end tests in a real browser |
| [jsdom](https://github.com/jsdom/jsdom) · [fake-indexeddb](https://github.com/dumbmatter/fakeIndexedDB) | 25.0.1 · 6.2.9 | A browser environment for the interface tests |
| [@resvg/resvg-js](https://github.com/yisibl/resvg-js) · [jpeg-js](https://github.com/jpeg-js/jpeg-js) | 2.6.2 · 0.4.4 | The npm package's PNG and PDF chart tests |
| Python: NumPy, SciPy, scikit-learn, statsmodels, pandas, PyTorch | see the [Documentation (*Local Usage*)](https://spinoml.com/#/docs/nocode/local#tests) | Reference implementations for the scientific tests |

**In the npm package** (`spinoml`, Node.js 22 or later)

| Library | Version | What we use it for |
|---|---|---|
| [Apache ECharts](https://echarts.apache.org) | 6.1.0 | Drawing the charts (server-side SVG) |
| [Papa Parse](https://www.papaparse.com) | 5.7.2 | Reading CSV files, as No-Code |
| [math.js](https://mathjs.org) | 15.3.0 | Parsing the expressions of "New column from a formula" |
| [@resvg/resvg-js](https://github.com/yisibl/resvg-js) (optional) | any (tested with 2.6.2) | PNG and PDF chart export |
| [jpeg-js](https://github.com/jpeg-js/jpeg-js) (optional) | any (tested with 0.4.4) | PDF chart export |

The engine (WebAssembly) and the No-Code code it shares are bundled into the package. Their notices are in [`sdk/node/THIRD_PARTY_NOTICES.md`](sdk/node/THIRD_PARTY_NOTICES.md).

The tutorial dataset is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed CC BY 4.0.
