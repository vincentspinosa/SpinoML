A wholesaler wants to know which customers do not buy like the others. It can be an error in an order, a fraud, or a very good customer nobody has noticed. Nobody can say in advance what "unusual" looks like: this is *anomaly detection*.

## What you will build {#result}

A model that gives each customer a score, from usual to unusual, and says which ones deserve a look. It also scores new customers.

![The scores of the 440 customers](img:scores)

On the right of the dashed line are the 5 % most unusual customers.

**Time:** about 15 minutes. The script itself runs in a few seconds.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir customers
cd customers
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

Put the ZIP file in your folder, next to `tutorial.mjs`:

{{download}}

Each row is a customer of a wholesaler in Portugal, with what it spent in a year:

| Column | Meaning |
|---|---|
| `Channel` | 1: hotel, restaurant or café. 2: shop |
| `Region` | 1: Lisbon. 2: Porto. 3: elsewhere |
| `Fresh`, `Milk`, `Grocery`, `Frozen` | Fresh, dairy, grocery and frozen products |
| `Detergents_Paper` | Cleaning products and paper |
| `Delicassen` | Delicatessen (written this way in the file) |

## 1. Load the data and look at it {#step-1}

{{code load}}

{{output load}}

Compare `median` and `mean`: the mean is much higher everywhere. A few very large customers pull it up. This is typical of money, and it matters for the next steps.

## 2. A first try {#step-2}

An **isolation forest** has a simple idea. It cuts the data at random, again and again, and counts how many cuts it takes to leave each customer alone. A customer like many others needs a lot of cuts. An unusual one is alone very quickly.

{{code first}}

{{output first}}

`contamination: 0.05` is your choice: it says that you want to look at 5 % of the customers. The model does not know how many anomalies there are.

Look at the result: they are simply the **largest** customers. The wholesaler knows them already.

## 3. Compare proportions, not amounts {#step-3}

The difference between 100 and 1,000 is as interesting as the one between 10,000 and 100,000: ten times more. The **logarithm** makes them equal. It is the usual step for amounts of money.

{{code log}}

{{output log}}

The list has changed, and is more interesting:

- the first customer buys almost nothing;
- the second one buys frozen products, and nearly no fresh ones;
- the third one is large, but takes nearly no fresh or frozen products;
- the last one was already in the first list: it is unusual in both ways.

What you compare decides what you find. **Preparing the data matters more here than choosing the model.**

## 4. Look at the scores {#step-4}

{{code chart}}

The chart is at the top of this page. Most customers are together on the left. There is no gap between them and the others: "unusual" is a matter of degree. The threshold only says where you stop looking.

## 5. Why this customer? {#step-5}

A score is not an explanation. Before you call a customer, know what is strange:

{{code why}}

{{output why}}

It spent 1 to 7 % of what a typical customer spends, on every product. Perhaps it is a new customer, or one that left during the year. The model cannot know: it shows where to look, and a person decides.

## 6. Score new customers {#step-6}

{{code new}}

{{output new}}

The new customers are given as they are, with the amounts that they spent. The model holds the logarithm of step 3, and applies it itself.

For this kind of model, a prediction is −1 for an unusual row and 1 for a usual one. The second customer buys a lot of dairy and cleaning products, but almost no groceries: this combination does not exist in the data, even if each amount alone is possible.

## Check your result {#check}

| | Expected |
|---|---|
| Customers | 440 |
| Highest score, without and with the logarithm | 0.79 and 0.70 |
| Scores of the two new customers | 0.37 and 0.72 |

## The complete script {#script}

{{script}}

## Going further {#further}

- **Do it by type of customer:** a hotel and a shop do not buy the same things. Keep one `Channel` at a time with [`filterRows`](#/docs/preprocessing/rowSelection/filterRows).
- **Find groups rather than exceptions:** [Find groups without knowing the answer](#/tutorials/penguins).
- **Handle extreme values as a preparation step**, before training another model: [`outliers`](#/docs/preprocessing/outliers/outliers).
- **All the settings:** [IsolationForest](#/docs/models/IsolationForest).
