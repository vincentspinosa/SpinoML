# Changelog

What changed in each version of the npm package `spinoml`.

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
