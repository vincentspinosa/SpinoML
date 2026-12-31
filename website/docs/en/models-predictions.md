`trainedModel.predict(data)` predicts new rows. **data** is one row or several, as plain objects, a `Dataset`, or the path of a CSV file. This page explains what happens before and after the computation.

## Give new data as they are {#what-to-give}

> [!IMPORTANT]
> One rule is enough: give new data as they are, before any preparation. The model prepares them itself.

A model keeps every step that its training data went through, with the values they learned: means, medians, categories, limits. These are the steps of the script given to **train**, and those that you ran on the dataset before. **predict** applies them to the new rows, with those values and not new ones. A new row goes through exactly what the training rows went through, whether it comes alone or with a million others.

```ts
import { DataScript, Dataset, GradientBoostingRegressor } from "spinoml";

const customers = await Dataset.load("customers.csv");
const script = new DataScript("Prepare")
  .add("scale_standard", { columns: ["age", "income"] })
  .add("one_hot", { columns: ["city"] });
const { model } = await new GradientBoostingRegressor().train("spending", customers, {
  script,
  features: { include: ["age", "income", "city"] },
});

// The age in years, the income as it is, the name of the city: nothing to scale, nothing to encode.
const output = await model.predict({ age: 42, income: 38000, city: "Paris" });
console.log(output.predictions[0]);
```

| What you have | What to give |
|---|---|
| New rows: the objects of a request or of a database, a CSV file, a `Dataset` | These rows, as they are |
| The test part that your script made, next to the training part | This part, as it is. SpinoML knows it, and does not prepare it twice |
| Rows that you prepared yourself | The same rows, before your preparation. The prepared ones are refused |
| A file that the steps of the model prepared, with the values of the training | The file, with `dataState: "preprocessed"` |
| A new file with the errors that `fixData` repaired in the training file | The file, repaired by the same **steps**: see [fixData](#/docs/data/fixData). Repairing a file is not preparing it |

> [!WARNING]
> Do not run your script on the new rows. A script holds the steps, not the values that they learned: run on three new customers, it would use the mean of these three customers instead of the mean of the training, and the predictions would be wrong.

The path of a file is the simplest choice for a file: it is read as the training file was, with its decimal comma, its dates, its marks for missing values and its types (a class written `1`, `2`, `3` that was a category stays one). A `Dataset` keeps the options it was loaded with. When they give other values than those of the training file would, **predict** refuses it, and says which options to give.

## The check of the columns {#checks}

The columns the model reads must be present, with a type it can use. Otherwise, **predict** throws `SchemaMismatchError`, whose message names the column. The same happens when a value is missing and no step of the model fills it. When a step fills it, a column that no row has is read as missing, and **warnings** of the output says so. Other columns are ignored.

The numbers must also mean the same thing. A column written in kg in the training data and in lb in the new file is refused. A unit that only one of the two files has, or hours without their time zone, are read as they are, and **warnings** of the output says so.

A category that the training never saw, or a missing one when none was missing in the training, throws `PreprocessingStateError`, unless the script accepts it: see [New categories](#/docs/data/preparation).

`trainedModel.inputSchema()` lists the columns to give: see [Validate the input](#/docs/integrate/validation).

## No step is applied twice {#preprocessing}

SpinoML knows what was done to a dataset in the same program, and to the objects that its `rows()` gives:

- the rows are as they were imported: the model prepares them;
- they come from the run that made the training data, as its test part does, or they went through the first steps of the model only: the model applies the steps that are left;
- they went through a script of their own: `PreprocessingStateError`. Give the rows as they were imported.

For a file, or for objects that come from elsewhere, it looks at the data. A column that only the preparation makes (`city_Paris`), a number where the training had a text, an age of `-0.53` where the training had `18` to `78`: the rows look already prepared, and nothing says with which values. **predict** throws `PreprocessingStateError`, and says what it saw. When there is only a doubt, it predicts, and **warnings** says what to check.

No check can see everything: `0.4` can be a real rate, or an age already scaled. So the rule does not change: give the rows as they are.

**dataState** answers when an error asks: `"raw"` for rows that are not prepared, `"preprocessed"` for rows that went through the steps of the model, with the values of the training.

A table made by joining datasets, by stacking them or by grouping rows is a new table: the new rows have its columns, and the model keeps the steps that come after it. The steps done before are lost: **warnings** of the training says so, and **predict** refuses rows that were not prepared like the training data. Put the datasets together first, and give the other steps to **train**: see [Several datasets](#/docs/data/preparation#several-datasets).

## Classes and probabilities {#classes}

For a classification, **predictions** holds the classes, and **proba** the probability of each class, in the order of **classLabels**. With two classes, the positive class (**positiveClass**) is predicted when its probability is above 0.5 (at 0.5 exactly, the model decides). **threshold** changes this limit: the positive class is then predicted from this probability, included. A lower one finds more positive cases, and gives more false alarms. The metrics and the confusion matrix follow it.

A column of `yes` and `no` is read as true and false. For such a target, **predictions** holds `true` and `false`, not your words, and **positiveClass** is `"true"`. **classLabels** always holds texts: `["false", "true"]`. To answer with your words: `output.predictions.map((prediction) => (prediction ? "yes" : "no"))`.

## Unusual rows {#extrapolation}

A model is reliable on rows like those it learned from. **predict** flags the others in **extrapolation**: values outside the range seen in training, or rows far from the training rows as a whole (Mahalanobis distance). A prediction for a flagged row deserves caution.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
const output = await model.predict("new_customers.csv");
output.predictions.forEach((prediction, i) => {
  if (output.extrapolation?.flagged[i]) console.log("Unusual row:", output.rowIndexes[i], prediction, output.extrapolation.outOfRange[i]);
});
```

## Metrics on new rows {#metrics}

When the rows hold the column to predict, `output.metrics` compares the predictions with the true values. `metrics.status` is then `"computed"`; otherwise, it says why there are none.

The numbers of the confusion matrix are in the data of its chart: `const { labels, counts } = (await Chart.create("confusion", { output })).data`. `counts[i][j]` is the number of rows of the class `labels[i]` that were predicted as `labels[j]`.

## A row that needs those before it {#history}

A step such as `lag` or `rolling` reads the rows before each row. Give **predict** the last known rows and the new one, in order, and choose the new one: `model.predict([...lastRows, newRow], { start: -1 })`. The rows that are not chosen are read by the preparation, and get no prediction. A complete example: [Forecasting from past values](#/docs/data/preparation#forecast).

## Comparing models {#compare}

`predictMany` predicts the same rows with several models, at the same time, and `compareModels` compares them:

```ts
import { Model, compareModels, predictMany } from "spinoml";

const models = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];
const outputs = await predictMany(models, "test.csv");
const comparison = await compareModels(outputs);
console.log(comparison.ranking);
console.log(comparison.pairs);
```

- **ranking** puts the models in order for each metric. Equal values share a rank.
- **pairs** tests every pair of models on the same rows. For a classification: McNemar's test on the accuracy, and DeLong's test on the ROC AUC when both models give probabilities. For a regression: the paired t-test and the Wilcoxon signed-rank test on the absolute errors.

A small p-value means that chance alone would rarely give such a difference on these rows. Models that do not predict the same target, classes or rows are not compared, and the reason is given.

`PredictionRun.of(outputs)` keeps the models, their predictions and the comparison in one file.
