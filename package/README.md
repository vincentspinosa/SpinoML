# SpinoML

**All-in-one ML npm package, with Data preprocessing, Model training & inference, & Visualization.**

12 types of ML models, 54 data operations, 30 metrics and 26 types of charts, for your Node.js applications. Free, open source (MIT) and private: it makes no network request.

```bash
npm install spinoml
```

- **[Documentation](https://spinoml.com/#/docs):** every class, function and parameter, with an example for each.
- **[Tutorials](https://spinoml.com/#/tutorials):** nine projects, step by step.
- **For your AI:** tell your AI to read `node_modules/spinoml/llms.txt`. This file leads to the whole Documentation, in small files, and says which ones to read for each task. It is also at [spinoml.com/llms.txt](https://spinoml.com/llms.txt).
- **[Integrate SpinoML in an application](https://spinoml.com/#/docs/integrate):** servers, Next.js, Electron, databases, bundlers.

You need Node.js 22.12 or later, on Linux, macOS or Windows. `import` and `require` both work, the types are included, and nothing is compiled at installation.

## A complete example

The dataset is included in the package, so you can run this file as it is:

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

## In your application

Rows go in, JSON comes out, and the interface stays yours.

**1. Train a model once**, in a script or a background job, and save it:

```js
import { Dataset, DataScript, RandomForestClassifier } from "spinoml";

const customers = await Dataset.load("customers.csv"); // or Dataset.fromRows(rows)
const script = new DataScript("Customers").add("one_hot", { columns: ["city"] });
await script.save("customers_script.json");
const { model } = await new RandomForestClassifier().train("churned", customers, { script });
await model.save("churn_model.json"); // or JSON.stringify(model), to keep it in a database
```

**2. Load it when your server starts, and predict the rows of each request.** Give them as they are: the model holds its preparation, and applies it itself:

```js
import { Model } from "spinoml";

const model = await Model.load("churn_model.json");
await model.warmUp();

const output = await model.predict({ age: 42, city: "Paris", income: 38000 }, { metrics: false });
console.log(output.predictions[0], output.classLabels, output.proba?.[0]);
```

**3. Check what you receive.** The model describes the input it expects, as a JSON Schema: use it to check a request, or to build a form.

```js
import { Model } from "spinoml";

const model = await Model.load("churn_model.json");
console.log(JSON.stringify(await model.toJsonSchema(), null, 2));
```

**Long trainings** run on worker threads, so your server keeps answering. Follow them, or stop them:

```js
import { DataScript, MLP } from "spinoml";

const script = await DataScript.load("customers_script.json");
const signal = AbortSignal.timeout(60_000); // stops the training after a minute
const run = new MLP({ epochs: 50 }).train("churned", "customers.csv", { script, signal });
for await (const progress of run) console.log(progress.stage, `${progress.done}/${progress.total}`);
const result = await run;
console.log(result.summary.test);
```

**Charts** are images, or data that you draw in your own page:

```js
import { Chart, Dataset } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
await chart.save("income.svg"); // or .png, .pdf, .html, .csv, .json
console.log(Object.keys(chart.toJSON())); // the values, and the options for Apache ECharts
```

More: [a complete HTTP API](https://spinoml.com/#/docs/integrate/http-api), [Next.js](https://spinoml.com/#/docs/integrate/nextjs), [Electron](https://spinoml.com/#/docs/integrate/electron), [storing models](https://spinoml.com/#/docs/integrate/storage), [bundlers](https://spinoml.com/#/docs/integrate/bundlers) and [deployment](https://spinoml.com/#/docs/integrate/deploy).

## The modules

| Import | What it holds |
|---|---|
| `spinoml` | Everything below except the preprocessing functions, plus `SpinoML` (settings) and the errors |
| `spinoml/data` | `Dataset`, `DataScript`, `Data`, `fixData`, printing and profiles |
| `spinoml/preprocessing` | The 54 operations as functions, and one sub-module per category (`spinoml/preprocessing/scaling`…) |
| `spinoml/models` | `Model`, the model classes, training, search, trained models, predictions and comparisons |
| `spinoml/charts` | `Chart`, `listChartKinds` |

**The models:**

| Task | Model classes (algorithm id) |
|---|---|
| Regression | `LinearRegression` (`linear_regression`) · `Ridge` (`ridge`) · `Lasso` (`lasso`) · `RandomForestRegressor` (`random_forest_regressor`) · `GradientBoostingRegressor` (`gradient_boosting_regressor`) · `MLP` (`mlp`, regression and classification) |
| Classification | `LogisticRegression` (`logistic_regression`) · `RandomForestClassifier` (`random_forest_classifier`) · `GradientBoostingClassifier` (`gradient_boosting_classifier`) · `CalibratedClassifier` (`calibrated`) |
| Clustering | `KMeans` (`kmeans`) |
| Anomaly detection | `IsolationForest` (`isolation_forest`) |
| Baselines | `DummyRegressor` (`dummy_regressor`) · `DummyClassifier` (`dummy_classifier`) |

PNG and PDF charts need two optional packages: `npm install @resvg/resvg-js jpeg-js`.

## Errors

Every error is a `SpinoMLError` with a stable `code`, a clear message and `details`. The package never exits your process.

```js
import { LogisticRegression, OptionError } from "spinoml";

try {
  new LogisticRegression({ C: -1 });
} catch (error) {
  if (error instanceof OptionError) console.log(error.code, error.message);
  else throw error;
}
```

[All the errors](https://spinoml.com/#/docs/spinoml/errors)

## Limits

- **Data:** it is kept in memory. With the default settings, count on **25 million values** (rows × columns), for example 2.5 million rows and 10 columns. [What sets this limit, and how to go further](https://spinoml.com/#/docs/integrate/performance).
- **Files:** a CSV file can't be larger than 512 MB.
- **Trainings:** each one uses one processor core and 4 GB of memory at most. Several run at once.

Data that needs more memory gives an error that your program can catch, `MemoryLimitError`. Going past these limits is the first item of the [roadmap](https://github.com/vincentspinosa/SpinoML#roadmap).

## Accuracy and privacy

- **Accuracy:** every computation is compared, number by number, with scikit-learn, SciPy, statsmodels, NumPy, pandas or PyTorch. [The proof, and how to reproduce it](https://spinoml.com/#/docs/accuracy).
- **Privacy:** no telemetry, no analytics, no account. A test blocks the network and checks that the package never tries to use it.

## Feedback

Feedback on how to improve SpinoML is very welcome: if the problem you need to solve requires new types of plots, ML models, metrics or data operations, please send us an email at [spinoml@proton.me](mailto:spinoml@proton.me).

And in the regrettable case where you would discover a bug / an error in SpinoML, please open an issue on the [repository](https://github.com/vincentspinosa/SpinoML/issues).

What changed in each version is in the [changelog](https://github.com/vincentspinosa/SpinoML/blob/main/CHANGELOG.md).

## Licence

[MIT License](LICENSE). Copyright (c) 2026 Vincent Spinosa. Everything you create with SpinoML belongs to you, including for commercial use.

SpinoML uses [Apache ECharts](https://echarts.apache.org), [Papa Parse](https://www.papaparse.com) and the formula parser of [math.js](https://mathjs.org): their notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The included dataset is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
