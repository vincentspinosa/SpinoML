## Privacy and where your data lives {#privacy}

Everything runs in your browser. Your files are read on your device and never sent anywhere: SpinoML makes no network request after the page has loaded, has no server, no account, no analytics and no cookies. See the [privacy policy](#/legal/privacy).

The session (datasets, scripts, models, trainings, predictions, plots) lives in the browser tab and is gone when you close it: download what you want to keep (see [Keeping your work](#/docs/nocode/accounts#keep)). Only the values remembered for each form, and the import options remembered for each file name, are stored in this browser.

## Capacity {#capacity}

How long each algorithm and preprocessing step takes, and how much memory it uses, measured on a reference machine for growing numbers of rows (with 8 features). Use it to judge what a dataset of your size will take; times on your machine differ, the growth with the number of rows does not.

{{capacity}}

## Reproducibility {#reproducibility}

Every random choice (splits, initialisations, sampling) comes from SpinoML's own generator (xoshiro256), seeded by the seed you set where the random step is configured (the download section of a script, the training configuration, the seed of Predict, a step's own seed; 0 by default), with a separate stream for each use. The same seed, data and settings give the same result on any machine. SpinoML does not reproduce NumPy's or scikit-learn's random draws: deterministic computations match the reference libraries, random ones match them in distribution. Each algorithm's page lists where it differs from its reference.

## Keyboard shortcuts {#shortcuts}

| Keys | Action |
|---|---|
| Ctrl/Cmd + Enter | The page's main action (scan the file again, run the script, start training, make predictions) |
| Ctrl/Cmd + Z | Undo in the Script Builder |
| Ctrl/Cmd + Shift + Z, or Ctrl + Y | Redo in the Script Builder |

In a text field, the browser's own undo and new lines keep working.

## Supported browsers {#browsers}

A current version of Chrome, Edge, Firefox or Safari, with WebAssembly and JavaScript enabled. SpinoML is tested with Chromium. Large datasets need a desktop browser: one tab's computation memory is limited (often to 2–4 GiB).

## Licence, citation and credits {#licence}

SpinoML is free and open-source software under the [MIT License](https://github.com/vincentspinosa/SpinoML/blob/main/LICENSE). Copyright (c) 2026 Vincent Spinosa.

Everything you create with SpinoML (datasets, scripts, models, predictions, plots, reports) belongs to you, and you may use it for any purpose, including commercial use. The licence covers SpinoML's own code: anyone may use, copy, modify, distribute and sell it, as long as the copyright notice and the licence text are kept with it. The software is provided as is, without warranty. The source code is on [GitHub](https://github.com/vincentspinosa/SpinoML).

The npm package `spinoml` (SpinoML NodeJS) is under the same MIT License. It does not bundle its three dependencies, Apache ECharts (Apache License 2.0), Papa Parse (MIT) and math.js (Apache License 2.0): npm installs them with their own licences, and their notices are in `sdk/node/THIRD_PARTY_NOTICES.md` in the source code.

To cite SpinoML: Spinosa, V. (2026). *SpinoML* (version 1.0.0) [Computer software]. [https://github.com/vincentspinosa/SpinoML](https://github.com/vincentspinosa/SpinoML)

The tutorial dataset is *Breast Cancer Wisconsin (Diagnostic)* by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
