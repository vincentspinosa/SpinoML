In this tutorial, you go from a CSV file to a model that estimates the price of houses in California. You do what a real project does: look at the data, prepare it, compare several models, measure the best one honestly, and use it.

## What you will build {#result}

A model that takes a description of a district and gives its median house price, with an average error of about $30,000. Without a model, by always answering the average price, the error is about $92,000.

![Predicted and actual prices of 4,128 districts that the model has never seen](img:predicted-vs-actual)

Each point is a district that the model has never seen. The closer it is to the dashed line, the better the prediction.

**Time:** about 20 minutes. The script itself runs in less than a minute.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir house-prices
cd house-prices
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

Put the file in your folder, next to `tutorial.mjs`. This command does it, on macOS, Linux and Windows:

{{download}}

Each row is a **district** of California in the census of 1990, with 600 to 3,000 inhabitants:

| Column | Meaning |
|---|---|
| `longitude`, `latitude` | Where the district is |
| `housing_median_age` | The median age of its houses, in years |
| `total_rooms`, `total_bedrooms` | All the rooms, and all the bedrooms, of the district |
| `population`, `households` | Its inhabitants, and its homes |
| `median_income` | The median income, in tens of thousands of dollars |
| `ocean_proximity` | A category: near the ocean, near the bay, inland… |
| `median_house_value` | The median price of a house, in dollars. **This is what the model predicts** |

## 1. Load the data and look at it {#step-1}

Always start by looking. `Dataset.load` reads the file and detects the type of each column. `target` names the column to predict.

{{code load}}

You should see:

{{output load}}

Two columns need work before a model can use them:

- **`total_bedrooms` has 207 missing values.** Most models refuse a row with a hole.
- **`ocean_proximity` is a category.** Models only read numbers.

## 2. Keep some districts apart {#step-2}

A model can learn its data by heart, and be useless on anything else. The only honest measure is on rows it has never seen. So split the districts in three parts, before anything else:

- **train** (60 %): the model learns from these;
- **validation** (20 %): to compare several models and choose one;
- **test** (20 %): used once, at the very end, for the final score.

Why two parts to measure? Because choosing the best of several models on the same rows favours the lucky one. The test part has not been part of any choice.

{{code split}}

{{output split}}

`seed` fixes the random draw: with the same seed, you get the same three parts as in this tutorial.

## 3. Prepare the data {#step-3}

A `DataScript` is the list of the preparation steps:

{{code prepare}}

{{output prepare}}

- **`impute_simple`** fills the missing bedrooms with the median, a value that very large districts do not pull up.
- **`expression`** creates two columns. The total number of rooms mostly says how big the district is. The number of rooms **per household** says how big the houses are, which is closer to their price.
- **`one_hot`** replaces the category with one column of 0 and 1 per value.

Nothing is transformed yet: the script goes to the training. The median is then learned from the training part only. Learning it from all the districts would let the test part influence the model.

`script.validate` checks the steps against the data, without running them.

## 4. Start with a simple model {#step-4}

A linear regression is quick, and gives you a reference to beat:

{{code linear}}

{{output linear}}

`mae` is the *mean absolute error*: how far the prediction is from the price, on average. It is in dollars, so it is easy to judge. `baselineSummary` is the error of a model that learns nothing, and always answers the mean price.

The linear regression almost halves the error: the data does say something about the price. But it can only add effects up. It cannot learn that a high income counts more near the ocean than inland.

> [!NOTE]
> The results are in `summary.test` because the rows of `validationData` are the test of this training. They are your validation part, not your test part.

## 5. Try a stronger model {#step-5}

*Gradient boosting* builds small decision trees one after the other. Each one corrects the errors of those before it. Trees can combine columns, such as the income and the place.

{{code boosting}}

{{output boosting}}

With its default settings, it already does much better than the linear regression. More trees (`nEstimators`), each asking more questions (`maxDepth`), do better again. The second one takes about 15 seconds.

Larger is not always better: at some point, the model learns the details of its training rows, and the error on the validation part goes up. To try many settings at once, use [`model.search`](#/docs/models/evaluation#search).

## 6. See what the model uses {#step-6}

{{code importances}}

Open `importances.svg` in your browser:

![The importance of each column in the model](img:importances)

The **income** of the district is by far the most useful column. The new column `people_per_household` is among the first ones, before all the raw totals: creating it was worth it.

This is what the model relies on, not what causes the prices.

## 7. The final score {#step-7}

The choice is made: you can now use the test part, once.

{{code test}}

{{output test}}

The average error is close to the one on the validation part: the model does as well on new districts. An R² of 0.84 means that the model explains 84 % of the differences between prices.

Look at the chart, `predicted-vs-actual.svg` (it is the one at the top of this page). On the right, many points form a vertical line, at $500,000. **The census did not record higher prices**: every district above this limit has the same value in the file. The model cannot learn what the data does not say, so do not trust it for the most expensive districts.

## 8. Save the model and use it {#step-8}

{{code use}}

{{output use}}

The file `house-prices.json` holds the model **and** its preparation: you give a district as it is, with a missing value and a category, and the model prepares it by itself. This is all your application needs.

## Check your result {#check}

If you used the same file and the same seeds, you have exactly these numbers:

| | Expected |
|---|---|
| Error when always answering the mean | $91,674 |
| Linear regression | $50,589 |
| Gradient boosting, default settings | $37,053 |
| Gradient boosting, 300 trees of depth 5 | $30,748 |
| Final error, on the test part | 29,883 dollars |

If a number is different, first check the number of rows (20,640) and the three sizes of step 2.

## The complete script {#script}

{{script}}

## Going further {#further}

- **Leave out the districts at the price limit**, with [`filterRows`](#/docs/preprocessing/rowSelection/filterRows), and see how the error changes.
- **Search better settings** with [`model.search`](#/docs/models/Model/search).
- **Know how sure you are:** the metrics of `output.metrics.values` have a confidence interval, in `ci`.
- **Serve this model** to other programs: [An HTTP API](#/docs/integrate/http-api).
- **Understand the steps:** [Preparing data for a model](#/docs/data/preparation) and [How a model is measured](#/docs/models/evaluation).
