## Privacy and where your data lives {#privacy}

Everything runs on your machine, in the Node.js process and its worker threads. Your files are read where they are and written only where you say: SpinoML makes no network request, has no telemetry, no analytics and no account. See the [privacy policy](#/legal/privacy).

Nothing is kept between two runs of your program except the files you write. The files are the No-Code website's: a script, a model, a report or a chart written by the package opens in the website, and the other way round.

## Capacity {#capacity}

How long each algorithm and preprocessing step takes, and how much memory it uses, measured on a reference machine for growing numbers of rows (with 8 features). The package runs the same engine, so the same figures apply: use them to judge what a dataset of your size will take. Times on your machine differ; the growth with the number of rows does not. Several trainings run at once on the worker threads, one processor core each.

{{capacity}}

## Reproducibility {#reproducibility}

Every random choice (splits, initialisations, sampling) comes from SpinoML's own generator (xoshiro256), seeded by the seed you set (a script's `output.seed`, the `seed` of `train` and `predict`, a step's own seed; 0 by default), with a separate stream for each use. The same seed, data and settings give the same result on any machine, and the same result as the No-Code website. SpinoML does not reproduce NumPy's or scikit-learn's random draws: deterministic computations match the reference libraries, random ones match them in distribution.

## File formats and compatibility {#formats}

The package reads every file format the No-Code website reads: model files (`spinoml-model` v1 and v2), scripts (2.x, and the legacy 1.0 pipelines), Fix scripts, model configurations, training configurations, checkpoints, prediction runs and chart documents (v1). A file of a newer major version than the package knows is refused with `UnsupportedFormatError`: update the package to read it.

The website's ZIP downloads are read too: every function that reads one of these files also takes a ZIP the website downloaded (several files as one ZIP, or an element's ZIP), and reads the one file of its kind inside it; `Dataset.loadZip` reads every table of a ZIP of datasets.

## Errors {#errors}

Every error the package throws is a `SpinoMLError` with a stable `code`, a message and `details`: see [Errors](#/docs/nodejs/spinoml/errors). The package never exits the process; only the `spinoml` command sets an exit code.

## Known test failures {#known-failures}

The known test failures and harmless test messages (for example, one corpus check that fails on Apple Silicon) are listed in `tests/KNOWN_FAILURES.md` in the [source code](https://github.com/vincentspinosa/SpinoML).

## Licence, citation and credits {#licence}

SpinoML is free and open-source software under the [MIT License](https://github.com/vincentspinosa/SpinoML/blob/main/LICENSE). Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, plots, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, distribute and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty.

To cite SpinoML: Spinosa, V. (2026). *SpinoML* (version 1.0.0) [Computer software]. [https://github.com/vincentspinosa/SpinoML](https://github.com/vincentspinosa/SpinoML)

The package uses [Apache ECharts](https://echarts.apache.org) (Apache License 2.0) to draw the charts, Papa Parse (MIT) to split CSV files into fields, and math.js (Apache License 2.0) to parse formulas. The tutorial dataset is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
