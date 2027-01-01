# Preprocessing: choose the operations

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`spinoml/preprocessing` holds every preprocessing step as a function: `scaleStandard`, `imputeKnn`, `oneHot`, `dateParts`, `join`… Each one takes a `Dataset` and its options (the step's parameters), and returns a new version of the dataset; the input is kept as it was.

The functions are grouped in sub-modules, one per category (`spinoml/preprocessing/scaling`, `spinoml/preprocessing/missing`…). `spinoml/preprocessing` exports them all, and each category as a namespace object too: `preprocessing.scaling.scaleStandard`.

Called directly on a dataset, a step that learns from the data (a scaler, an imputer, an encoder) learns from every row: fine to explore, not to evaluate a model. To prepare data for a model, put the steps in a [DataScript](llms/data/scripts.md) that splits first: the steps then learn from the training part only.

## Choosing the columns

- **columns** (`ColumnSelectorInput`; optional, default none for most steps): The columns the step works on. Give a list of names, or of numbers from 0: `["age", "income"]`, `[0, 3]`. Or choose columns by what they are: `{ rules: [{ by: "type", types: ["numeric"] }] }` takes every numeric column. Rules take the features only: name a column that has another role (`"target"`, `"id"`, `"weight"`…).
  - `"union"`: Only for `concat_rows`: every column of the datasets.
  - `"intersection"`: Only for `concat_rows`: the columns that all the datasets have.
  - **mode** (`"include" | "exclude"`; optional, default `"include"`): What the choice below means.
    - `"include"`: The step applies to these columns.
    - `"exclude"`: The step applies to every column but these.
  - **explicit** (`Array<string | number>`; optional, default `[]`): Columns given one by one: names, or numbers from 0.
  - **rules** (`ColumnRule[]`; optional, default `[]`): Columns chosen by what they are: `{ by: "type", types: ["numeric"] }`.
    - **by** (`"type" | "role" | "name" | "missingPct" | "cardinality"`; required): What the rule looks at.
      - `"type"`: The type of the column. Give **types**.
      - `"role"`: The role of the column. Give **roles**.
      - `"name"`: The name of the column. Give **match** and **value**.
      - `"missingPct"`: The percentage of missing values, 0 to 100. Give **op** and **value**.
      - `"cardinality"`: The number of different values. Give **op** and **value**.
    - **types** (`TypeGroup[]`; optional): The types to choose, when **by** is `"type"`.
      - `"numeric"`: Integer, Float and Boolean.
      - `"categorical"`: Categorical.
      - `"text"`: Text.
      - `"temporal"`: Date and Datetime.
      - `"Integer"`: Whole numbers.
      - `"Float"`: Decimal numbers.
      - `"Boolean"`: true or false.
      - `"Categorical"`: Categories: a text that repeats, such as a city.
      - `"Text"`: Free text, such as a comment.
      - `"Date"`: A day: `2024-12-31`.
      - `"Datetime"`: A day and a time, to the millisecond: `2024-12-31T18:30:00`.
    - **roles** (`Role[]`; optional): The roles to choose, when **by** is `"role"`.
      - `"feature"`: The models learn from it.
      - `"target"`: The column to predict. One column at most.
      - `"id"`: An identifier: kept beside the data, never given to a model.
      - `"group"`: Rows with the same value belong together (one patient, one customer): `"group_kfold"` keeps them in the same part. One column at most.
      - `"time"`: The order of the rows in time, for `"temporal"` and `"time_series_cv"`. One column at most.
      - `"weight"`: How much each row counts in the training: a number, 0 or more, never missing (0: the row is not used). The models don't learn from it. One column at most.
      - `"stratify"`: Every part of a split gets the same share of each of its values. One column at most.
      - `"exclude"`: Left out of the training.
    - **match** (`"equals" | "prefix" | "suffix" | "contains" | "regex"`; optional): How the name is compared with **value**, when **by** is `"name"`.
      - `"equals"`: The name is **value**.
      - `"prefix"`: The name starts with **value**.
      - `"suffix"`: The name ends with **value**.
      - `"contains"`: **value** is somewhere in the name.
      - `"regex"`: The regular expression in **value** finds something in the name.
    - **op** (`"<" | "<=" | ">" | ">=" | "=="`; optional): How the number is compared, when **by** is `"missingPct"` or `"cardinality"`.
      - `"<"`: Less than **value**.
      - `"<="`: Less than or equal to **value**.
      - `">"`: More than **value**.
      - `">="`: More than or equal to **value**.
      - `"=="`: Exactly **value**.
    - **value** (`string | number`; optional): The text to compare with, when **by** is `"name"`; the number, for `"missingPct"` and `"cardinality"`.
    - **caseSensitive** (`boolean`; optional, default `false`): When **by** is `"name"`: whether `Age` and `age` are different.
      - `true`: They are different.
      - `false`: They are the same.
  - **combine** (`"any" | "all"`; optional, default `"any"`): With several rules, how many a column must meet.
    - `"any"`: At least one.
    - `"all"`: All of them.

## Every operation

### Feature selection (llms/preprocessing/featureSelection.md)

- `drop_columns` (function `dropColumns`): Remove the selected columns.
- `keep_columns` (function `keepColumns`): Keep the selected feature columns and drop the other features.
- `correlation_filter` (function `correlationFilter`): For every pair of features with |r| above the threshold (training rows), drop one: the one LESS correlated with the target when a target exists, otherwise the later column.

### Row selection (llms/preprocessing/rowSelection.md)

- `filter_rows` (function `filterRows`): Keep the rows where a formula is true (non-zero), e.g. [age] >= 18 and [country] == "FR".
- `sample_rows` (function `sampleRows`): Random sample of rows (a count or a fraction), with or without replacement, reproducible from the seed.
- `drop_duplicates` (function `dropDuplicates`): Remove rows that repeat the values of the selected columns, keeping the first, the last, or none of them.
- `sort_rows` (function `sortRows`): Stable sort by the selected columns, in the order they are given (the first one decides, the next ones separate the equal rows).

### One-hot encoding (llms/preprocessing/oneHot.md)

- `one_hot` (function `oneHot`): One 0/1 column per training category.

### Other encodings (llms/preprocessing/otherEncodings.md)

- `encode_ordinal` (function `encodeOrdinal`): Replace each category by its position 0, 1, 2… in a chosen order: code-point order, first appearance in training, or a custom order (e.g. low < medium < high).
- `rare_group` (function `rareGroup`): Replace categories rarer than a threshold in training (and unseen ones) by a single label.
- `recode` (function `recode`): Rename or merge categories: { Fr: "France", FR: "France" }.
- `target_encode` (function `targetEncode`): Replace each category by the average of the target for that category (for two classes, the share of the positive one).

### Normalization (llms/preprocessing/normalization.md)

- `scale_minmax` (function `scaleMinmax`): Map the training range [min, max] onto [low, high].

### Scaling (llms/preprocessing/scaling.md)

- `scale_standard` (function `scaleStandard`): Subtract the mean and divide by the standard deviation learned on training rows.
- `scale_robust` (function `scaleRobust`): Subtract the median and divide by an inter-quantile range (robust to outliers).

### Transform (llms/preprocessing/transform.md)

- `log` (function `log`): Logarithm of x + shift (natural, base 2 or base 10), or log(1 + x).
- `yeo_johnson` (function `yeoJohnson`): Power transform towards normality; λ by maximum likelihood on training rows (or fixed), optionally standardized.
- `binning` (function `binning`): Discretize into bins: equal width, equal frequency (quantile) or explicit edges, learned on training rows.
- `cast` (function `cast`): Convert columns to another type.
- `rename_column` (function `renameColumn`): Give one column a new (unique) name.
- `add_row_index` (function `addRowIndex`): New integer column with the current row position (0- or 1-based).
- `polynomial_features` (function `polynomialFeatures`): Add products of the selected columns up to a degree (x², x·y, x²·y…), or only interactions between different columns.
- `group_stats` (function `groupStats`): Add to every row a statistic of its group: with groupBy "size" and stat "mean", each row gets the average price of its size, not of the row itself.

### Missing values (llms/preprocessing/missing.md)

- `impute_simple` (function `imputeSimple`): Replace missing values by a statistic learned on training rows, or by a constant.
- `impute_knn` (function `imputeKnn`): Fill each missing value with the (weighted) mean of the k most similar training rows that have the value, using a NaN-aware Euclidean distance over the selected columns.
- `impute_group` (function `imputeGroup`): Fill missing values with the training mean, median or most frequent value of the row's group (e.g. per site); groups unseen in training use the overall training value.
- `missing_indicator` (function `missingIndicator`): Add a 0/1 column marking where each selected column is missing.
- `fill_forward` (function `fillForward`): Fill each missing value with the previous observed value, in the current row order (sort first), optionally within groups.
- `interpolate_linear` (function `interpolateLinear`): Fill interior gaps between neighbours: linearly (spaced by an order column, or by row position), with the nearest neighbour (the earlier one at equal distance), or with the previous value (pad).
- `drop_rows_missing` (function `dropRowsMissing`): Remove rows whose selected columns are missing: any, all, or more than a threshold.

### Outliers (llms/preprocessing/outliers.md)

- `outliers` (function `outliers`): Detect values outside bounds learned on training rows and cap them, set them missing, replace them by the training median, or flag them.
- `outliers_remove_rows` (function `outliersRemoveRows`): Remove the training rows where any selected column is outside the bounds learned on training rows (validation and test rows are kept).

### Text (llms/preprocessing/text.md)

- `text_match` (function `textMatch`): New true/false column: the text equals a value, is in a list, starts / ends with, contains, or matches a regular expression.
- `text_length` (function `textLength`): Number of characters (Unicode code points) of each value.
- `text_extract` (function `textExtract`): Keep the first match of a regular expression (or one of its groups).
- `text_case` (function `textCase`): Trim whitespace (both ends, start or end), lower case, upper case, title case (each word starts upper case), capitalize (first character upper case, the rest lower case) or swap case (locale-independent).
- `text_replace` (function `textReplace`): Replace every occurrence of a literal text or regular expression.
- `text_concat` (function `textConcat`): Join the selected columns into one text column with a separator.
- `text_count` (function `textCount`): New column: the number of non-overlapping occurrences of a text (or regular expression) in each value.

### Dates (llms/preprocessing/dates.md)

- `date_parts` (function `dateParts`): Extract calendar fields from date / datetime columns: year, quarter, month, day, day of week (Monday = 0), day of year, ISO week, hour, minute, second, weekend / month / quarter / year start and end flags, and the day and month names (English).
- `date_difference` (function `dateDifference`): Elapsed time between two date / datetime columns (selected minus 'other'), or since a fixed reference date, in days, hours, minutes or seconds (fractional).
- `cyclical_encode` (function `cyclicalEncode`): Map a periodic numeric value (hour, month, day of week, angle…) to two columns sin(2πx/period) and cos(2πx/period), so that the end of the cycle is close to its start.
- `lag` (function `lag`): The value of the previous row (or of `periods` rows before; negative: after), in the current order, and within each group with groupBy.
- `diff` (function `diff`): The difference with the previous row (or with `periods` rows before), or the relative change.
- `rolling` (function `rolling`): A statistic of the last `window` rows, the current one included, within each group with groupBy.

### Combine datasets (llms/preprocessing/combine.md)

- `concat_rows` (function `concatRows`): Append the rows of other datasets, matching columns by NAME (never by position): keep all columns (union, missing where absent) or only the shared ones (intersection).
- `join` (function `join`): Add the columns of another dataset to the rows with the same key.

### Reshape (llms/preprocessing/reshape.md)

- `group_by` (function `groupBy`): One row per combination of the key columns (in their order of appearance), with aggregates of the selected columns: count, sum, mean, median, min, max, std, var, first, last, nunique, quantile, mode.

### Class imbalance (llms/preprocessing/imbalance.md)

- `smote` (function `smote`): Create synthetic training rows for the smaller classes by interpolating between a row and one of its k nearest same-class neighbours (selected numeric columns).

### New column from a formula (llms/preprocessing/formula.md)

- `expression` (function `expression`): Compute a numeric column from an allow-listed formula over [column] references (evaluated in Wasm; a result that is not a finite number becomes missing): arithmetic, comparisons, and / or / not, if(cond, a, b) or cond ? a : b, mod / %, floor, ceil, trunc, sign, round(x, decimals), atan2, hypot, rowmean / rowsum / rowstd / rowmin / rowmax / rowcount(…), ismissing([col]), and [text column] == "value".

### Split (llms/preprocessing/split.md)

- `split_train_test` (function `splitTrainTest`): Random (optionally stratified) train / test partition, reproducible from the seed.
- `split_train_val_test` (function `splitTrainValTest`): Three partitions (e.g. 60 / 20 / 20): fit on train, tune on validation, report on test.
- `split_temporal` (function `splitTemporal`): Earliest rows for training, latest for validation / test (never shuffled).
- `split_group` (function `splitGroup`): Whole groups (patients, sites, users…) go to train or test, never both — avoids leakage between related rows.
