# Useful information

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Useful Information

### Privacy and where your data lives

Everything runs on your machine, in the Node.js process and its worker threads. Your files are read where they are and written only where you say: SpinoML makes no network request, has no telemetry, no analytics and no account. See the [privacy policy](https://spinoml.com/#/legal/privacy).

Nothing is kept between two runs of your program, except the files you write.

### Capacity

How long each algorithm and preprocessing step takes, and how much memory it uses, measured on a reference machine for growing numbers of rows (with 8 features). Use it to judge what a dataset of your size will take: times on your machine differ, but they grow with the number of rows in the same way. Several trainings run at once on the worker threads, one processor core each.

Models, for the largest number of rows measured (8 columns):
- Linear regression (OLS): 256000 rows, 1.3 s, 313 MiB, time grows as rows^0.84
- Ridge regression: 256000 rows, 1.2 s, 321 MiB, time grows as rows^0.99
- Lasso: 256000 rows, 1.2 s, 255 MiB, time grows as rows^1.01
- Baseline: constant regressor: 256000 rows, 1.2 s, 198 MiB, time grows as rows^1.01
- Baseline: majority class: 256000 rows, 885 ms, 30 MiB, time grows as rows^0.94
- Logistic regression: 256000 rows, 2.6 s, 127 MiB, time grows as rows^0.92
- K-Means: 256000 rows, 2.5 s, 73 MiB, time grows as rows^0.81
- Isolation Forest: 256000 rows, 4.8 s, 66 MiB, time grows as rows^0.94
- Random forest (regression): 16000 rows, 9.2 s, 284 MiB, time grows as rows^1.25
- Calibrated classifier: 16000 rows, 41.5 s, 2533 MiB, time grows as rows^1.98
- Gradient boosting (regression): 64000 rows, 13.9 s, 61 MiB, time grows as rows^1.15
- Gradient boosting (classification): 16000 rows, 8.1 s, 8 MiB, time grows as rows^1.19
- Random forest (classification): 64000 rows, 21.4 s, 896 MiB, time grows as rows^1.22
- Neural network (MLP): 64000 rows, 10.2 s, 59 MiB, time grows as rows^0.97

Operations, for the largest number of rows measured (8 columns):
- Keep columns: 256000 rows, 3.6 s, 34 MiB, time grows as rows^1.08
- Drop columns: 256000 rows, 791 ms, 3 MiB, time grows as rows^0.91
- Change type: 256000 rows, 4.4 s, 34 MiB, time grows as rows^1.09
- Sort rows: 256000 rows, 4.1 s, 34 MiB, time grows as rows^1.09
- Drop duplicate rows: 256000 rows, 4.6 s, 34 MiB, time grows as rows^1.06
- Sample rows: 256000 rows, 1.6 s, 20 MiB, time grows as rows^1.05
- Add a row number: 256000 rows, 2.8 s, 34 MiB, time grows as rows^0.97
- Impute missing values: 256000 rows, 3.8 s, 68 MiB, time grows as rows^0.92
- Missing-value indicator: 256000 rows, 5.1 s, 66 MiB, time grows as rows^1.12
- Forward fill: 256000 rows, 3.2 s, 34 MiB, time grows as rows^1.05
- Linear interpolation: 256000 rows, 3.7 s, 85 MiB, time grows as rows^1.03
- Drop rows with missing values: 256000 rows, 3.4 s, 34 MiB, time grows as rows^1.07
- KNN imputation: 256000 rows, 3.9 s, 124 MiB, time grows as rows^1.04
- Treat outliers: 256000 rows, 3.9 s, 163 MiB, time grows as rows^1.02
- Remove outlier rows: 256000 rows, 4.5 s, 126 MiB, time grows as rows^1.10
- Standardize (z-score): 256000 rows, 3.6 s, 103 MiB, time grows as rows^1.07
- Min-max scale: 256000 rows, 3.5 s, 103 MiB, time grows as rows^1.09
- Robust scale: 256000 rows, 4.8 s, 140 MiB, time grows as rows^1.08
- Yeo-Johnson transform: 256000 rows, 8.5 s, 222 MiB, time grows as rows^1.04
- Bin values: 256000 rows, 2.7 s, 103 MiB, time grows as rows^0.95
- One-hot encode: 256000 rows, 3.6 s, 50 MiB, time grows as rows^1.08
- Ordinal encode: 256000 rows, 3.6 s, 38 MiB, time grows as rows^1.04
- Group rare categories: 256000 rows, 3.9 s, 34 MiB, time grows as rows^1.05
- Recode / merge categories: 256000 rows, 3.2 s, 34 MiB, time grows as rows^0.99
- Target encode: 256000 rows, 3.8 s, 54 MiB, time grows as rows^1.05
- Text match (0/1): 256000 rows, 3.7 s, 38 MiB, time grows as rows^1.04
- Text length: 256000 rows, 3.3 s, 38 MiB, time grows as rows^1.01
- Extract with a regular expression: 256000 rows, 3.2 s, 34 MiB, time grows as rows^1.05
- Trim / change case: 256000 rows, 3.2 s, 34 MiB, time grows as rows^1.08
- Concatenate text columns: 256000 rows, 4.0 s, 34 MiB, time grows as rows^1.09
- Cyclical encoding: 256000 rows, 9.0 s, 148 MiB, time grows as rows^1.09
- Lag / lead: 256000 rows, 7.4 s, 101 MiB, time grows as rows^1.10
- Difference / % change: 256000 rows, 6.2 s, 101 MiB, time grows as rows^1.05
- Rolling window: 256000 rows, 6.2 s, 101 MiB, time grows as rows^1.03
- Polynomial and interaction features: 256000 rows, 16.0 s, 272 MiB, time grows as rows^1.06
- Drop highly correlated features: 256000 rows, 4.5 s, 175 MiB, time grows as rows^1.05
- SMOTE over-sampling: 256000 rows, 3.5 s, 34 MiB, time grows as rows^1.06
- Split train / test: 256000 rows, 2.0 s, 29 MiB, time grows as rows^0.97
- Split train / validation / test: 256000 rows, 1.6 s, 23 MiB, time grows as rows^1.04

### Reproducibility

Every random choice (splits, initialisations, sampling) comes from SpinoML's own generator (xoshiro256), seeded by the seed you set (a script's `output.seed`, the **seed** of **train** and **predict**, a step's own seed; 0 by default), with a separate stream for each use. The same seed, data and settings give the same result on any machine. SpinoML does not reproduce NumPy's or scikit-learn's random draws: deterministic computations match the reference libraries, random ones match them in distribution. Each model's page says what it matches, and [For scikit-learn users](llms/scikit-learn.md) says what differs.

### File formats

Every file SpinoML writes to be read again is JSON, with a `format` and a version that are checked when the file is read:

| File | Written by | Read by | `format` |
|---|---|---|---|
| Trained model, with its preparation | `trainedModel.save` | `Model.load` | `spinoml-model` |
| Preprocessing script | `script.save` | `DataScript.load`, **train** (**script**) | `spinoml-script` |
| Fix script | `fixReport.saveFixScript` | `fixData` (**steps**) | `spinoml-fix-script` |
| Model settings, not trained | `model.saveConfig` | `Model.fromConfig` | `spinoml-model-config` |
| Training settings: target, features, roles, script, measure, seed | `result.saveTrainingConfig` | **train** (**config**) | `spinoml-training-config` |
| Paused training | **train** (**checkpoint**) | **train** (**resumeFrom**) | `spinoml-training-checkpoint` |
| Predictions on the rows the model has not seen, or on new rows | `result.saveOutputs`, `output.saveOutputs` | `Chart.create` (**outputsFile**) | `spinoml-model-outputs` |
| Metrics | `result.saveMetrics` | `TrainingResult.fromFiles` | `spinoml-metrics-report` |
| Several models on the same rows | `predictionRun.save` | `PredictionRun.load` | `spinoml-prediction-run` |
| Chart (also inside its SVG, PNG and PDF files) | `chart.save` | `Chart.load` | `spinoml-chart` |

A file of a newer major version than the package knows is refused with `UnsupportedFormatError`: update the package to read it.

### Errors

Every error the package throws is a `SpinoMLError` with a stable **code**, a message and **details**: see [Errors](llms/errors.md). The package never exits the process.

### Feedback

Feedback on how to improve SpinoML is very welcome: if the problem you need to solve requires new types of plots, ML models, metrics or data operations, please send us an email at [spinoml@proton.me](mailto:spinoml@proton.me).

Would ready-made interface components (a training report, a prediction form, a data table…) help you? Tell us which ones by email: they will be built from your feedback.

And in the regrettable case where you would discover a bug / an error in SpinoML, please open an issue on the [repository](https://github.com/vincentspinosa/SpinoML/issues).

### Licence, citation and credits

SpinoML is free and open-source software under the [MIT License](https://github.com/vincentspinosa/SpinoML/blob/main/LICENSE). Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, plots, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, distribute and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty.

To cite SpinoML: Spinosa, V. (2026). SpinoML (version 1.0.1) [Computer software]. [https://github.com/vincentspinosa/SpinoML](https://github.com/vincentspinosa/SpinoML)

The package uses [Apache ECharts](https://echarts.apache.org) (Apache License 2.0) to draw the charts, Papa Parse (MIT) to split CSV files into fields, and the formula parser of math.js (Apache License 2.0). Their notices are in the package's `THIRD_PARTY_NOTICES.md`. The tutorial dataset is “Breast Cancer Wisconsin (Diagnostic)” by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
