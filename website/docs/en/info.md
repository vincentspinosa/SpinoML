## Privacy and where your data lives {#privacy}

Everything runs on your machine, in the Node.js process and its worker threads. Your files are read where they are and written only where you say: SpinoML makes no network request, has no telemetry, no analytics and no account. See the [privacy policy](#/legal/privacy).

Nothing is kept between two runs of your program, except the files you write.

## Capacity {#capacity}

How long each algorithm and preprocessing step takes, and how much memory it uses, measured on a reference machine for growing numbers of rows (with 8 features). Use it to judge what a dataset of your size will take: times on your machine differ, but they grow with the number of rows in the same way. Several trainings run at once on the worker threads, one processor core each.

{{capacity}}

## Reproducibility {#reproducibility}

Every random choice (splits, initialisations, sampling) comes from SpinoML's own generator (xoshiro256), seeded by the seed you set (a script's `output.seed`, the **seed** of **train** and **predict**, a step's own seed; 0 by default), with a separate stream for each use. The same seed, data and settings give the same result on any machine. SpinoML does not reproduce NumPy's or scikit-learn's random draws: deterministic computations match the reference libraries, random ones match them in distribution. Each model's page says what it matches, and [For scikit-learn users](#/docs/scikit-learn) says what differs.

## File formats {#formats}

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

## Errors {#errors}

Every error the package throws is a `SpinoMLError` with a stable **code**, a message and **details**: see [Errors](#/docs/spinoml/errors). The package never exits the process.

## Feedback {#feedback}

Feedback on how to improve SpinoML is very welcome: if the problem you need to solve requires new types of plots, ML models, metrics or data operations, please send us an email at [spinoml@proton.me](mailto:spinoml@proton.me).

Would ready-made interface components (a training report, a prediction form, a data table…) help you? Tell us which ones by email: they will be built from your feedback.

And in the regrettable case where you would discover a bug / an error in SpinoML, please open an issue on the [repository](https://github.com/vincentspinosa/SpinoML/issues).

## Licence, citation and credits {#licence}

SpinoML is free and open-source software under the [MIT License](https://github.com/vincentspinosa/SpinoML/blob/main/LICENSE). Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, plots, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, distribute and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty.

To cite SpinoML: Spinosa, V. (2026). SpinoML (version 1.0.2) [Computer software]. [https://github.com/vincentspinosa/SpinoML](https://github.com/vincentspinosa/SpinoML)

The package uses [Apache ECharts](https://echarts.apache.org) (Apache License 2.0) to draw the charts, Papa Parse (MIT) to split CSV files into fields, and the formula parser of math.js (Apache License 2.0). Their notices are in the package's `THIRD_PARTY_NOTICES.md`. The tutorial dataset is “Breast Cancer Wisconsin (Diagnostic)” by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
