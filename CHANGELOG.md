# Changelog

What changed in each version of the npm package `spinoml`.

## 1.0.2 (1 January 2027)

**Larger tables, and a clear error when the memory is not enough.** With the default settings, count on 25 million values, for example 2.5 million rows and 10 columns: [what fits, and how to go further](https://spinoml.com/#/docs/integrate/performance).

```bash
npm install spinoml@latest
```

Nothing was renamed or removed, and the models, scripts and charts saved with 1.0.0 and 1.0.1 still open.

### Corrected: large tables

- **More than about 120,000 rows.** `fixData` failed, and so did the loading of a file that needs fixing ("Maximum call stack size exceeded").
- **`KMeans` with a target** failed for many sizes above 23,000 rows. With exactly 32,768 rows, or a multiple of it, the score `ari` was wrong.
- **Large random forests** could be trained, but not saved ("Invalid string length"). Their files now take half the space, and a model that is still too large gives a clear error.
- **A CSV file of more than 512 MB** gave an error about its encoding. The error now says that the file is too large.

### New: a clear error when the memory is not enough

Until now, Node.js stopped the whole program. Reading, repairing, preparing, training, predicting and exporting now throw a [`MemoryLimitError`](https://spinoml.com/#/docs/spinoml/errors/MemoryLimitError), which your program can catch. It says how much memory is needed, and how to give it:

```
The dataset 'sales.csv' requires about 9.6 GB of memory, exceeding the 4.0 GB available. Start Node.js with more memory: node --max-old-space-size=12000 app.js
```

Node.js can still stop a program whose own data fill the memory.

### Less memory

- **Your data** take about 3 times less memory once they are read.
- **Reading:** a file of more than 5 MB is read in its own thread, which can use up to half of the memory of the computer. Your program keeps answering meanwhile.
- **The worker threads** forget the datasets that your program no longer uses.
- **Trainings** need much less, for example:

| Training | 1.0.1 | 1.0.2 |
|---|---|---|
| Linear regression, 256,000 rows and 8 columns | 329 MB | 84 MB |
| Random forest, 64,000 rows and 8 columns | 939 MB | 150 MB |
| Random forest with `maxDepth: 10`, 50,000 rows and 10 columns | 511 MB | 20 MB |

### Faster

- **Linear regression and `Ridge` with many columns:** 22 seconds instead of 458, for 250,000 rows and 100 columns on a Mac.
- **The checks of the data before each training:** a `Lasso` on 256,000 rows and 8 columns takes 0.9 second instead of 2.4.
- **Predictions of one row at a time** take about 15% less time.

### To know when you update

- The numbers of a linear regression or of `Ridge` can differ from those of 1.0.1 after about the 12th digit. The other models give the same numbers.
- A model file of more than 1 MB is now written without line breaks. Its content is the same.

## 1.0.1 (1 January 2027)

**Please update:** this version corrects errors of 1.0.0 that could give wrong results without a message.

```bash
npm install spinoml@latest
```

Nothing was renamed or removed, and the models, scripts and charts saved with 1.0.0 still open. 1.0.0 is no longer on npm.

### Corrected: reading data

- **Accents in files of more than 1 MB.** Some UTF-8 files were read with the wrong encoding (`Hélène` became `HÃ©lÃ¨ne`).
- **Decimals of a second.** `10:00:00.900` was read as `10:00:00`. The milliseconds are now kept, from a file, a text or a `Date`, and a warning says when a time has more than three decimals.
- **`dateDifference`** read a reference with a time and no offset, such as `2024-03-01T00:00:00`, in the time zone of the computer. The result could be some hours too long or too short.
- **`fixData`** changed the times of a prepared dataset to UTC.

### Corrected: dates with a time

- **Groups.** `lag`, `diff`, `rolling` and `fillForward` with such a column in `groupBy` put all the rows in one group. In `groupBy`, `nunique` always gave 1, and `mode` the first value.
- **Formulas.** `[when] == "2024-03-01T10:00:00"` was never true. It now compares the times.
- **Display.** `cast`, `textConcat`, the charts and the names of classes showed `1709287200000` instead of the date. The partial dependence chart of such a column had one single value.

### Corrected: formulas

- **Yes/no columns.** `[paid] == "yes"` was never true, and `[paid] != "yes"` was always true: `filterRows` kept no row, or every row.
- **Numbers between quotes.** The same happened with a number written with extra zeros, such as `[price] == "1.50"`.

### Corrected: whole numbers of more than 15 digits

Identifiers and times in nanoseconds could be rounded, so that two different numbers became the same one:

- `join` could bring the values of another row;
- formulas could keep other rows;
- splits by time and time series validations could test on the oldest rows;
- `groupBy` (`min`, `max`), `cast`, `concatRows`, `predict` with rows, the names of classes and the profile could give or use a rounded number.

They now keep all their digits. When a calculation would round them, a message says it, and says what to do.

### Corrected: profile and charts

- **`mostFrequent`**, in the profile, gave the first 8 categories of the file. It now gives the 8 most frequent ones.
- **Box plots and grouped bars** left out groups without a message when there were too many. They now say it, in their title and their warnings. In grouped bars, the percentages now count all the rows.

### Corrected: models

- **`ccpAlpha`** pruned only the first trees of a large random forest. It now prunes every tree: the results of such a forest change.

### Corrected: Documentation

- **`filterRows`:** the example of a formula was written with `=`, which is refused. It is `==`: `[age] >= 18 and [city] == "Paris"`.
- The Documentation now says how to compare a text, a date, yes or no, and a long whole number in a formula.

### Faster

With the same results:

- **Gradient boosting for numbers, and isolation forest with `contamination`:** about 2.4 seconds less for a training on 80,000 rows. The gain grows with the number of rows and, for the loss `huber`, with the number of trees.
- **Random forests with `criterion: "absolute_error"`:** about 3 times faster on 2,000 rows.

### To know when you update

- In a formula, a text that the column can't contain is now an error, instead of a comparison that is never true. Write `[day] == "2024-03-01"`, not `[day] == "01/03/2024"`.
- In a formula, a whole number of more than 15 digits goes between quotes: `[user] == "1234567890123456789"`.
- The `min` and `max` of a column of whole numbers, in `groupBy`, are now whole numbers: `3` instead of `3.0` in a CSV file.

## 1.0.0 (31 December 2026)

First version.
