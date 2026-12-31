# Charts: Regression

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

How far the predictions of a quantity are from the true values, and whether the errors follow a pattern.

## Predicted vs actual

The prediction of each row against its true value. Its name is `"pred_vs_actual"`.

#### When to use it

The first chart to look at after a regression.

#### How to read it

- A point on the diagonal is a perfect prediction.
- Points that leave the diagonal at one end: the model is wrong for the largest or smallest values.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.

Signature:
```ts
Chart.create("pred_vs_actual", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **set** (`string`): The rows drawn: `test`, `validation`, `train` or `out-of-fold`.
- **target** (`string`): The target.
- **yTrue** (`number[]`): The true values.
- **predictions** (`number[]`): The predictions.
- **residuals** (`number[]`): The true value − the prediction.
- **rowIds** (`string[]`): The identifiers of the rows.
- **trend** (`null`): Always null here.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LinearRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LinearRegression();
const result = await model.train("spending", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("pred_vs_actual", { result });
await chart.save("pred_vs_actual.svg");
```

## Residuals

The error of each row against its prediction. Its name is `"residuals_vs_fitted"`.

#### When to use it

To see whether a regression misses something.

#### How to read it

- Good: a flat cloud around 0.
- A curve: the model misses a pattern. Try [polynomialFeatures](llms/preprocessing/transform.md), or a model based on trees.
- A funnel: the errors grow with the value. Try the logarithm of the target.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.

Signature:
```ts
Chart.create("residuals_vs_fitted", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.
- **trend** (`boolean`; optional, default `true`): Draw the lowess curve of the residuals: it should stay near 0.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **set** (`string`): The rows drawn: `test`, `validation`, `train` or `out-of-fold`.
- **target** (`string`): The target.
- **yTrue** (`number[]`): The true values.
- **predictions** (`number[]`): The predictions.
- **residuals** (`number[]`): The true value − the prediction.
- **rowIds** (`string[]`): The identifiers of the rows.
- **trend** (`{ x: number[]; y: number[] } | null`): The curve drawn through the errors.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LinearRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LinearRegression();
const result = await model.train("spending", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("residuals_vs_fitted", { result });
await chart.save("residuals_vs_fitted.svg");
```
