A model learns from numbers, without missing values, and often on similar scales. Preparing the data is what makes a real table fit for a model: keep the useful columns, fill missing values, turn categories into numbers, scale.

In SpinoML, this is a **script**: a `DataScript`, an ordered list of steps. Each step is one of the operations of [spinoml/preprocessing](#/docs/preprocessing), given by its id.

```ts
import { DataScript } from "spinoml";

const script = new DataScript("Customers")
  .add("keep_columns", { columns: ["age", "income", "city", "churned"] })
  .add("impute_simple", { columns: ["income"], strategy: "median" })
  .add("one_hot", { columns: ["city"] })
  .add("scale_standard", { columns: ["age", "income"] });
await script.save("customers_script.json");
```

`script.validate(dataset)` says what is wrong before anything runs, for example a column that an earlier step removed.

## New categories {#new-categories}

One day, a row will hold a category that the training never saw. By default, `one_hot` refuses it, and the message names it: a spelling mistake (`Male` for `male`) doesn't become a silent wrong answer. A rare category causes the same error during a cross-validation, when all its rows are in the test part. Choose what to do in the script:

- `.add("rare_group", { columns: ["city"], minCount: 10 })` before `one_hot`: the rare categories, and the new ones, become `Other`.
- `.add("one_hot", { columns: ["city"], handleUnknown: "ignore" })`: a new category is none of the known ones.

An operation that makes columns names them after the first one, such as `city_Paris` or `name_extract`. Its page gives the names, and `rename_column` changes one.

## The split comes first {#split-first}

A model must be measured on rows it has not seen. The preparation must not see them either.

Many steps learn from the data: a scaler learns a mean, an imputer a median, an encoder the list of the categories. If they learn from every row, information about the test rows reaches the model, and its scores are too good to be true. This is called a leak.

SpinoML splits the rows before the steps that learn, and those steps learn from the training rows only. They are then applied, unchanged, to the other rows. There are two ways to do it:

### Give the script to the training {#script-in-train}

This is the simplest, and the safest: the script learns again inside every training part, even in a cross-validation.

```ts
import { Dataset, DataScript, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const result = await new RandomForestClassifier().train("churned", dataset, { script });
console.log(result.summary);
```

### Let the script split the data {#script-split}

When you want the parts themselves, for example as files:

```ts
import { DataScript, type SplitDatasets } from "spinoml";

const script = await DataScript.load("customers_script.json");
script.output = { mode: "train_val_test", percentages: [70, 15, 15], stratifyBy: "churned", seed: "42" };
const parts = (await script.run("customers.csv")) as SplitDatasets;
console.log(parts.train.nRows, parts.validation?.nRows, parts.test?.nRows);
```

**stratifyBy** keeps the same share of each class in every part.

## New data {#new-data}

The script prepares the training data. For new data, there is nothing to run: give the rows to **predict** as they are. The trained model holds the steps, with the values that they learned, and applies them itself.

> [!WARNING]
> Do not run the script on new rows: it would learn new values from them, and the predictions would be wrong. [Give new data as they are](#/docs/models/predictions#what-to-give) shows what to give in each case.

## One step at a time {#functions}

Each operation is also a function that takes a dataset and returns a new one: `scaleStandard(dataset, { columns: ["age"] })`. Called this way, a step that learns from the data learns from every row: fine to explore the data, not to measure a model. A dataset made this way says so in **explorationFit**. A model trained on it keeps these steps too, and applies them to new rows.

## Several datasets {#several-datasets}

A script can combine several datasets, named by letters: the first is `A`, the second `B`, and so on.

```ts
import { Dataset, DataScript } from "spinoml";

const [customers, orders] = await Dataset.loadMany(["customers.csv", "orders.csv"]);
const script = new DataScript("Customers and orders")
  .add("drop_duplicates", { inputs: ["B"], columns: ["customer_id"] })
  .add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["customer_id"], rightKeys: ["customer_id"] });
const joinedDataset = await script.run([customers!, orders!]);
console.log(joinedDataset);
```

- **inputs** says which dataset a step works on. Without it, the step works on `A`.
- A step that combines two datasets (`join`, `concat_rows`) writes its result in the first one, and uses up the second.
- One table must remain at the split, and at the end of the script.

> [!IMPORTANT]
> Combine the datasets in a script of their own (with the `group_by` that comes before the join, if there is one), and give the other steps to **train** as its **script**. The model keeps the steps that come after the join, not the join itself: for new customers, run the first script on the new files, and give the dataset that it makes to **predict**. As plain objects, new rows have the columns of the joined table.

The table has the columns of both datasets, the two key columns included when their names differ. A column that exists in both gets `_right` at the end of its name for the second one.

## Forecasting from past values {#forecast}

To predict tomorrow's sales from those of the last days, make the past values with `lag`, in the script given to **train**, and measure on the most recent rows with a `temporal` split:

```ts
import { DataScript, Dataset, LinearRegression } from "spinoml";

const dataset = await Dataset.load("daily_sales.csv", { roles: { day: "time" } });

const script = new DataScript("Past values").add("sort_rows", { columns: ["day"] });
for (let days = 1; days <= 7; days++) script.add("lag", { columns: ["sales"], periods: days });
script
  .add("date_parts", { columns: ["day"], parts: ["dayofweek"] })
  .add("drop_rows_missing", { columns: ["sales_lag7"] });

const result = await new LinearRegression().train("sales", dataset, {
  script,
  protocol: { kind: "temporal", test: 0.2, timeColumn: "day" },
});
console.log(result.summary.test);

const lastDays = dataset.rows().slice(-7);
const tomorrow = { day: "2026-07-01", sales: null };
const output = await result.model.predict([...lastDays, tomorrow], { start: -1 });
console.log(output.predictions[0]);
```

- The first rows have no past values: `drop_rows_missing` leaves them out of the training.
- The first rows of the test read the last ones of the training, as they will in real life. No row reads a later one.
- To predict, give as many past rows as the longest `lag`, then the new row. `{ start: -1 }` asks for the last row only.
- The other columns are features too, and their value for tomorrow must be given. Leave out those that you will not know in time, such as the temperature: `roles: { day: "time", temperature: "exclude" }`.
- To predict several days, predict the first one, write its prediction in its row, add the next day, and so on.
- `lag` counts rows, not days: the file must have one row for each day. With several shops or products, `groupBy` keeps their values apart.
- Compare the error with a simple answer, such as the value of 7 days before.
- A tree model (a random forest, a gradient boosting) never predicts beyond the values it has seen. For sales that keep growing, start with a linear model.

## Keeping and reusing a script {#save}

`script.save("script.json")` writes the steps and their settings, and `DataScript.load` reads them. `script.toJSON()` and `DataScript.fromJSON(value)` do the same without a file. Keep a script to train again, not to predict: the model holds its steps, and the values that they learned.

A trained model keeps the steps that prepared its training data, with the values they learned: you do not need the script to predict. See [How predictions work](#/docs/models/predictions).
