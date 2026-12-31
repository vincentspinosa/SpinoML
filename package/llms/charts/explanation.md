# Charts: Understand a model

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

Which columns a model uses, how much, and in which direction.

## Coefficients

The coefficient of each column of a linear model, with its confidence interval when the model has one. Its name is `"coefficients"`.

#### When to use it

To explain a linear or a logistic regression.

#### How to read it

- To the right of 0, the prediction rises with the column; to the left, it falls.
- An interval that crosses 0: the effect may be none.
- Compare the sizes only when the columns are on the same scale: use [scaleStandard](llms/preprocessing/scaling.md) first.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- `LinearRegression`, `Ridge`, `Lasso` or `LogisticRegression`. The intervals exist for a linear regression, and for a logistic regression with two classes and `penalty: "none"`.

Signature:
```ts
Chart.create("coefficients", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **includeIntercept** (`boolean`; optional, default `false`): Draw the intercept too.
- **class** (`string`; optional, default `""`): With more than two classes: the class to draw. An empty text: the first one.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **title** (`string`): The title.
- **names** (`string[]`): The columns.
- **values** (`number[]`): Their coefficients.
- **low, high** (`number[] | null`): Their confidence intervals.
- **xName** (`string`): The name of the axis.
- **note** (`string`): What to know.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LinearRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LinearRegression();
const result = await model.train("spending", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("coefficients", { result });
await chart.save("coefficients.svg");
```

## Feature importances

How much the model uses each column. Its name is `"importances"`.

#### When to use it

To explain any model, and to find the columns that bring nothing.

#### How to read it

- A longer bar is a column that matters more.
- The most reliable is the permutation importance: how much the score drops when the column is shuffled. Train with `permutationImportance: true`.
- Two columns that say the same thing share their importance: each looks less useful than it is.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- Permutation importances, or a model with importances (forest, gradient boosting) or coefficients (linear models).

Signature:
```ts
Chart.create("importances", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **source** (`"auto" | "permutation" | "model" | "coefficients"`; optional, default `"auto"`): Where the importances come from.
  - `"auto"`: The first of the three that exists, in the order below.
  - `"permutation"`: How much the score drops when the values of a column are shuffled. Train with `permutationImportance: true`.
  - `"model"`: The importances of the model itself (random forest, gradient boosting).
  - `"coefficients"`: The absolute values of the coefficients (linear models).
- **top** (`number`; optional, default `20`): How many features are drawn, the most important first. A whole number ≥ 1 and ≤ 500.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **title** (`string`): The title.
- **names** (`string[]`): The columns, the most important first.
- **values** (`number[]`): Their importances.
- **low, high** (`number[] | null`): Their spread over the trainings.
- **xName** (`string`): The name of the axis.
- **note** (`string`): What to know.

### Differences from the reference

- Tree importances: Impurity importances follow scikit-learn's definition on SpinoML's own tree. When two features split a node equally well, scikit-learn picks one at random and SpinoML the first, so the importances of tied features can differ from scikit-learn's.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { RandomForestClassifier } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new RandomForestClassifier();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases", "spending"] }, permutationImportance: true });
const chart = await Chart.create("importances", { result });
await chart.save("importances.svg");
```

## Partial dependence

How the prediction changes when one column changes and the others stay. Its name is `"pdp_ice"`.

#### When to use it

To see in which direction, and in which shape, a column acts in a model that has no coefficients.

#### How to read it

- The thick line is the average over the rows; each thin line is one row.
- Thin lines that cross: the effect of the column depends on the others.
- Where the column has few rows, the line is a guess.

#### What it needs

- It is drawn from the result of a training (**result**).
- One column in **columns**.
- A training result. The column is one of those before the preparation, and goes in **columns**.

Signature:
```ts
Chart.create("pdp_ice", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **class** (`string`; optional, default `""`): Classification: the class whose probability is drawn. An empty text: the positive class, or the first one.
- **gridResolution** (`number`; optional, default `100`): How many values of the column are tried. A whole number ≥ 2 and ≤ 500.
- **lowerPercentile** (`number`; optional, default `0.05`): The first value tried, as a percentile of the column (0.05: 5 % of the rows are below). A number ≥ 0 and ≤ 1.
- **upperPercentile** (`number`; optional, default `0.95`): The last value tried, as a percentile of the column. A number ≥ 0 and ≤ 1.
- **iceLines** (`number`; optional, default `30`): How many rows are drawn one by one, behind the average. A whole number ≥ 0 and ≤ 300.
- **centered** (`boolean`; optional, default `false`): Start every line at 0, to compare their shapes.
- **maxRows** (`number`; optional, default `1000`): The most rows used: a sample is drawn beyond. A whole number ≥ 10.
- **seed** (`string`; optional, default `"0"`): The same seed draws the same rows again. Digits only: a text such as `"42"`, a whole number or a bigint.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **feature** (`string`): The column.
- **categorical** (`boolean`): Whether it holds categories.
- **grid** (`Array<number | string>`): The values tried.
- **average** (`number[]`): The mean prediction for each.
- **ice** (`number[][]`): The same, for each row drawn.
- **yName** (`string`): What is predicted.
- **centered** (`boolean`): Whether the lines start at 0.
- **nRows** (`number`): The rows used.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { RandomForestClassifier } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new RandomForestClassifier();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases", "spending"] } });
const chart = await Chart.create("pdp_ice", { result }, { columns: ["visits"] });
await chart.save("pdp_ice.svg");
```
