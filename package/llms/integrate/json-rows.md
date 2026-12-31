# Predict from JSON rows

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Predict from JSON rows

**predict** takes plain objects, as `JSON.parse` gives them: one row, or an array of rows.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
const rows = [
  { age: 42, city: "Paris", income: 38000 },
  { age: 27, city: "Lyon", income: null },
];
const output = await model.predict(rows);
console.log(output.predictions);
```

### What a row holds

- The columns of the training data, as they were before the preparation: an age in years, the name of a city. The model fills, encodes and scales by itself. Your application never does it: see [Give new data as they are](llms/models/predict.md).
- Other keys are ignored. You can send a whole customer record.
- The column to predict is not needed.
- The types are those of the training, not those of the JSON: a postal code learned as a category stays a category, even when it is sent as a number.
- A day is `"2027-03-31"`, or a `Date` at midnight, here or in UTC. An hour is an ISO 8601 text, `"2027-03-31T10:00:00"`, or a `Date`. The model reads the clock of the training: an hour written in another time zone is converted to it.
- True and false can be booleans, `1` and `0`, or `"yes"` and `"no"`, as in a CSV file.
- Numbers are in the unit of the training data, without the unit.
- `null`, `undefined`, `NaN`, an empty text and an absent key are missing values. The model accepts one only in a column where its preparation fills it. A key that differs only by its capital letters, spaces or underscores (`Income` for `income`) is refused, so that a value is not lost in silence.

A row that lacks a needed column, or holds a value of the wrong type, throws a `SpinoMLError` whose message names the column. To check before, see [Validate the input](llms/integrate/validation.md).

### The answer

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
const output = await model.predict({ age: 42, city: "Paris", income: 38000 }, { metrics: false });
const answer = {
  prediction: output.predictions[0],
  probabilities: Object.fromEntries((output.classLabels ?? []).map((label, i) => [label, output.proba?.[0]?.[i]])),
  unusual: output.extrapolation?.flagged[0],
};
console.log(JSON.stringify(answer));
```

- **predictions** has one value per row, in the same order.
- **proba** has one line per row, and one column per class, in the order of **classLabels**.
- `extrapolation.flagged` says which rows are unlike those the model learned from: show it, so that nobody trusts such a prediction blindly.
- **droppedRows** lists the rows the preparation removed, and **rowIndexes** the row of each prediction. They matter only when a model's script removes rows.

`output.toJSON()` gives everything as plain JSON. In JSON, `NaN` and infinite numbers do not exist: they become `null`.

### Training from JSON rows

`Dataset.fromRows` makes a dataset from the same kind of rows, for example the result of a database query:

```ts
import { DataScript, Dataset, LogisticRegression } from "spinoml";

export async function trainChurnModel(rows: Array<Record<string, string | number | boolean | null>>) {
  const dataset = await Dataset.fromRows(rows, { types: { zip_code: "Categorical" }, target: "churned" });
  const script = new DataScript("Prepare").add("one_hot", { columns: ["zip_code"] });
  return new LogisticRegression().train("churned", dataset, { script });
}
```

Numbers and booleans keep their type. A column of texts is read as in a CSV file: dates and categories are detected, and `"yes"` / `"no"` become booleans. **types** chooses the type yourself.

An uploaded CSV file is read with `Dataset.fromBuffer(bytes)`.
