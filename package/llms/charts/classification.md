# Charts: Classification

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

How well a model predicts classes: its right and wrong answers, and the quality of its probabilities.

## Confusion matrix

The number of rows of each true class, by predicted class. Its name is `"confusion"`.

#### When to use it

To see which classes the model confuses.

#### How to read it

- A line is a true class, and a column a predicted class: the right answers are on the diagonal.
- With a rare class, look at its line alone: a good accuracy can hide that it is never found.
- `normalize: "true"` shows the share of each true class that is found (its recall).

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.

Signature:
```ts
Chart.create("confusion", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.
- **normalize** (`"none" | "true" | "pred" | "all"`; optional, default `"none"`): What the cells show.
  - `"none"`: Numbers of rows.
  - `"true"`: Shares of each true class: a row of the matrix makes 100 %.
  - `"pred"`: Shares of each predicted class: a column of the matrix makes 100 %.
  - `"all"`: Shares of all the rows.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **set** (`string`): The rows drawn: `test`, `validation`, `train` or `out-of-fold`.
- **labels** (`string[]`): The classes.
- **counts** (`number[][]`): The rows: true class, then predicted class.
- **shown** (`number[][]`): What is drawn, after **normalize**.
- **normalize** (`string`): The value of the setting.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("confusion", { result });
await chart.save("confusion.svg");
```

## ROC curve

The positive cases found against the false alarms, for every threshold. Its name is `"roc"`.

#### When to use it

To compare classifiers without choosing a threshold. With a rare class, prefer the Precision–recall curve (in this file).

#### How to read it

- The closer the curve is to the top left corner, the better.
- The dashed diagonal is a model that answers at random.
- The AUC, in the legend, is 1 for a perfect model and 0.5 at random.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- A model that gives probabilities or decision scores. With more than two classes, there is one curve for each class against the others.

Signature:
```ts
Chart.create("roc", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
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
- **kind** (`string`): What is compared with the threshold: `probability` or `decision`.
- **curves** (`object[]`): One curve for each class.
  - **name** (`string`): The class.
  - **curve** (`object`): Its points, and its area.
    - **fpr, tpr** (`number[]`): The share of false alarms, and the share of positive cases found.
    - **thresholds** (`number[]`): The threshold of each point.
    - **auc** (`number`): The area under the curve.
  - **prevalence** (`number`): The share of the class.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("roc", { result });
await chart.save("roc.svg");
```

## Precision–recall curve

The precision against the recall, for every threshold. Its name is `"pr"`.

#### When to use it

When the positive class is rare: frauds, diseases, breakdowns.

#### How to read it

- Recall: the share of the positive cases that are found. Precision: the share of the alarms that are right.
- The closer the curve is to the top right corner, the better.
- The dashed line is a model that answers at random: the share of the positive class.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- A model that gives probabilities or decision scores.

Signature:
```ts
Chart.create("pr", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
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
- **kind** (`string`): What is compared with the threshold: `probability` or `decision`.
- **curves** (`object[]`): One curve for each class.
  - **name** (`string`): The class.
  - **curve** (`object`): Its points, and its area.
    - **precision, recall** (`number[]`): The two rates.
    - **thresholds** (`number[]`): The threshold of each point.
    - **f1** (`number[]`): The F1 of each threshold.
    - **averagePrecision** (`number`): The average precision: the area under the precision–recall curve.
  - **prevalence** (`number`): The share of the class.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("pr", { result });
await chart.save("pr.svg");
```

## Calibration

Whether the probabilities are right: 70 % should happen 7 times out of 10. Its name is `"reliability"`.

#### When to use it

When you use the probability itself (a risk, a price), and not only the class.

#### How to read it

- On the diagonal, the probabilities are right.
- Below it, the model is too sure; above it, not sure enough.
- The bars under the curve give the rows in each group: a point with few rows says little.
- [CalibratedClassifier](llms/models/CalibratedClassifier.md) corrects the probabilities.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- A model that gives probabilities.

Signature:
```ts
Chart.create("reliability", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.
- **bins** (`number`; optional, default `10`): How many groups of probabilities. A whole number ≥ 2 and ≤ 50.
- **strategy** (`"uniform" | "quantile"`; optional, default `"uniform"`): How the groups of probabilities are cut.
  - `"uniform"`: Groups of the same width: 0 to 0.1, 0.1 to 0.2….
  - `"quantile"`: Groups with the same number of rows.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **set** (`string`): The rows drawn: `test`, `validation`, `train` or `out-of-fold`.
- **strategy** (`string`): How the groups are cut.
- **curves** (`object[]`): One curve for each class.
  - **name** (`string`): The class.
  - **probPred** (`number[]`): The mean probability of each group.
  - **probTrue** (`number[]`): The share that was really positive.
  - **counts** (`number[]`): The rows of each group.
  - **edges** (`number[]`): The limits of the groups.
- **edges, hist** (`number[]`): The bars under the curve: their limits and their rows.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("reliability", { result });
await chart.save("reliability.svg");
```

## Threshold

The precision, the recall and the F1 for every threshold. Its name is `"threshold"`.

#### When to use it

To choose the **threshold** of **predict**, when a missed case and a false alarm do not cost the same.

#### How to read it

- A lower threshold finds more positive cases, and gives more false alarms.
- Two thresholds are marked: the best F1, and Youden's (the best sum of the two rates of right answers).

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- Two classes, and a model that gives probabilities or decision scores.

Signature:
```ts
Chart.create("threshold", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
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
- **positive** (`string`): The positive class.
- **curve** (`object`): The points of the curves.
  - (Its fields: above, under Precision–recall curve › Its values › curves › curve.)
- **bestF1** (`{ threshold: number; f1: number }`): The threshold with the best F1.
- **youden** (`number`): Youden's threshold.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("threshold", { result });
await chart.save("threshold.svg");
```
