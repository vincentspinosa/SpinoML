Real files are often badly written: a title above the column names, a comma too many, dates typed in two ways, kilograms and pounds in the same column. The preprocessing can't start on such a file, and correcting it by hand takes hours.

We made the `fixData()` module to save you this time. It is an automated script that finds the most common errors of a dataset and repairs them. It works like the creation of a model:

- **with nothing to configure:** `fixData("input.csv", "output.csv")` uses the default way to solve each error;
- **with every detail configured:** you choose what is done with each error, down to one column;
- **and everything in between:** you set one or two things, and leave the rest to the defaults.

`fixData()` is not made to preprocess your data down to the smallest detail. It makes the preprocessing **possible**, by removing the errors. Nothing locks you in: what it does can also be done step by step, with the options of [`Dataset.load`](#/docs/data/Dataset/load) and the [operations](#/docs/preprocessing) of a script.

## What you will build {#result}

A clean file, `orders_fixed.csv`, from a file with eight kinds of errors. First with one line of code, then with your own choices. At the end, the same repair runs on the file of the next month.

**Time:** about 10 minutes.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir fix-data
cd fix-data
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The file to repair {#file}

Copy these lines in a file named `orders.csv`, next to `tutorial.mjs`:

{{file orders.csv}}

It is short, but nearly everything is wrong in it:

- the first line is a title, not the names of the columns;
- order 1002 has a comma too many, and order 1004 has a field missing;
- two columns are named `customer`: the name and the city;
- a missing value is written `NA`, `?` or `n/a`;
- the prices have a sign and a thousands separator;
- the weights are in kilograms and in pounds;
- the dates are written in two ways, and `03/04/2024` can be 3 April or 4 March;
- `gift` is written `yes`, `No`, `TRUE` and `no`.

## 1. Look at the problem {#step-1}

{{code load}}

{{output load}}

The file is read, but it is not a table yet. **needsFixing** says why. A model or an operation that receives this dataset refuses it, with the same reason.

## 2. Repair it with one line {#step-2}

{{code default}}

{{output default}}

The table is there, in `first.dataset`, and written in `orders_fixed.csv`. (The column `note` is left out here, to keep the lines short.) The file `orders.csv` has not changed.

One column is not ready: the weights are still texts. The next step says why.

## 3. Read the report {#step-3}

Never use a repaired file without reading what was done:

{{code report}}

{{output report}}

Two answers need your attention:

- **to check:** the file doesn't say if `03/04/2024` is in April or in March. By default, the month is the number beside the year. The text gives the parameter to write if this is wrong.
- **NOT FIXED:** 3 kilograms and 11 pounds can't be compared, and `fixData()` doesn't guess what you want. Here too, the text gives the parameter to complete.

The notes at the end say what was removed, joined or renamed.

## 4. Set what matters {#step-4}

You know this shop: it writes the day first, and you want kilograms. Say these two things, and leave the rest to the defaults:

{{code choose}}

{{output choose}}

The unit worth 1 is the unit of the result: a pound is worth 0.4536 kilogram, so 11 lb is 4.9896 kg. Every column now has its type, and nothing is left to repair.

If each of your columns has only one unit, no coefficient is needed: `3 kg` is read as 3.

## 5. Configure every detail {#step-5}

Each error has a parameter with its name, and `ignore` leaves the errors that you list:

{{code detail}}

{{output detail}}

- `rows: "drop"` removed orders 1002 and 1004, instead of repairing them;
- `ignore: ["missing"]` left the words `NA` and `?` in the column of cities;
- `null` instead of a file name: nothing is written, the result is only in memory.

All the values of each parameter are in the table of the page [fixData](#/docs/data/fixData).

## 6. Replay the repair on the next file {#step-6}

The file of May will have the same errors. Save your repair, and run it again:

{{code replay}}

{{output replay}}

With **steps**, the same steps run in the same order, and nothing is guessed again. This is what you want for a file that comes every month.

## 7. Then the preprocessing starts {#step-7}

The file has no more errors, but the price of order 1004 is still missing. This is not an error of the file: what to do with it is a choice of preprocessing. Here, the median replaces it:

{{code next}}

{{output next}}

`fixData()` stops where this work begins.

## Check your result {#check}

| | Expected |
|---|---|
| Rows after the first repair | 5 |
| Errors found | 8 |
| Weight of order 1002, in kilograms | 4.9896 |
| Rows with `rows: "drop"` | 3 |

## The complete script {#script}

{{script}}

## Going further {#further}

- **Every error, its default and its values:** [fixData](#/docs/data/fixData).
- **What is read without any repair:** [Reading files](#/docs/data/files).
- **Prepare the clean data, and train a model:** [Predict house prices](#/tutorials/house-prices).
