SpinoML has no accounts and no server: nothing you do leaves your computer, and nothing you create is kept after you close the tab. **Files** take the place of an account: everything you create can be downloaded where you make it, kept where you want (a disk, a shared drive, a repository), and uploaded again in any browser, on any computer.

## Keeping your work {#keep}

Your work (datasets and their versions, scripts, models, trainings, predictions, plots) lives in the browser tab. A line at the top of each page reminds you of it, with the number of items not downloaded yet; closing or reloading the tab while some are not downloaded asks for confirmation first.

Every page has a **Download** button where things are made:

- a processed or fixed dataset (CSV), on Datasets and after a script run;
- a preprocessing script or a Fix script;
- a model configuration, a training configuration, a trained model and its outputs and metrics;
- the predictions of each model, under the results;
- each plot, as PNG, SVG, PDF or CSV.

File names say what each file is: `spinoml_<type>_<dataset>_<detail>_<date-time>`, for example `spinoml_dataset_housing_v2_20261222-1430.csv`.

## Remembered values {#remembered}

Every form starts from the values you used last time; **Reset to default**, on top of the form, goes back to SpinoML's values.

## Several files at once {#several-files}

When a download holds several files (a script's datasets, the parts of a split, all the plots of a dashboard), SpinoML asks each time: **one ZIP file**, or **the files one by one**.

## Standalone elements {#elements}

Every element can also travel alone, and every page has an upload button for its own elements: a script, or the ZIP of a script run with its datasets, on Preprocessing; a Fix script on Fix Dataset; a model, a training configuration or a paused training's checkpoint on Create & Train Models; trained models on Predict; a CSV dataset, a plot image or model outputs on Visualize Data.

Every file SpinoML writes for reuse is JSON with a `format` field and a version, checked when the file is opened again:

| Element | File | `format` |
|---|---|---|
| Preprocessing script | the steps and the download section | `spinoml-script` |
| Model configuration | algorithm and parameters | `spinoml-model-config` |
| Training configuration | target, features, evaluation, seed, search | `spinoml-training-config` |
| Training | model and weights; outputs; metrics report | `spinoml-model`, `spinoml-model-outputs`, `spinoml-metrics-report` |
| Paused training | checkpoint | `spinoml-training-checkpoint` |
| Predictions of one model | its outputs on the new rows (for Visualize Data) | `spinoml-model-outputs` |
| Plot | chart document (also inside exported PNG, SVG and PDF) | `spinoml-chart` |

Plot images (PNG, SVG, PDF) exported by SpinoML carry their chart document inside, so they open again as editable plots.
