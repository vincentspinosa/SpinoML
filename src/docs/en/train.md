The **Create & Train Models** page fits a model on a dataset and measures how well it does on rows it has not seen. It has two views:

- **Model Creation** — the model alone: *What do you want to predict?* (a number, a category, a yes/no question, or no target: groups, anomalies, dimensions — or *Show all models*), the model, and its settings. No dataset is needed. **Download Model** (the configuration as JSON, without weights), then go to **Train a Model** (or to Import when the session has no dataset). *Show all models* lists every model, with or without a dataset.
- **Train a Model** — what the training does with a model: the model (the one being edited, or one created earlier in this session: *Select a saved model*), the dataset, the target, the features, how the model is measured, the seed, and the search options. **Download Training Configuration** saves it as a JSON file, which **Upload Training Configuration** reads again. **Upload Model JSON** opens a model: one from Model Creation, or a trained one (training it again starts from scratch, with its settings). **Upload Checkpoint File** opens a paused training.

The answer to *What do you want to predict?* filters the models and the target: a number offers numeric columns, a category columns with a few distinct values, a yes/no question columns with exactly two values. The answer also checks the dataset: when no column fits it, Train a Model has no target to offer for it. Models that can stop early (gradient boosting, the MLP) show **Early stopping** in the basic settings; ticking it shows **Patience** (stages or epochs without improvement before stopping), the minimum improvement and the validation fraction.

When a training ends, its result (model, outputs, metrics) can be downloaded from the results, and used on Predict and Visualize Data during this session.

## Data and validation {#data}

Choose the **training dataset** (a session dataset, or *Import a file…*, which goes through the Import page and comes back), the **target** and the **features** (all the other usable columns by default). Then choose *How to measure the model*:

- **Split / cross-validate the training data**, with a method:
  - **Hold-out**: one train / test split. Quick; the score depends on which rows fell in the test part.
  - **k-fold cross-validation**: k parts, each the test part once; the score is the mean over the folds, with its spread. Stratified, repeated and group k-fold, leave-one-out, leave-p-groups-out and time-series cross-validation are offered too.
  - **Temporal hold-out**: trains on the earliest rows and scores on the latest, by the column with the role "time".
  - **No evaluation**: fits on every row; the scores are training scores and are optimistic.
- **Use a validation dataset**: a separate dataset (for example the validation part of a preprocessing script) is the test set.

> [!TIP]
> Keep a test dataset aside for the [Predict](#/docs/nocode/predict) page: it gives the final, unbiased score, after you have chosen the model with the validation scores.

## The training job {#job}

**Start Training** (or Ctrl/Cmd+Enter) starts a job. It runs in the background, in a worker: the page stays usable, the job list in the corner shows its progress, and it can be cancelled. The fitted model is the one trained on all the training rows; the scores come from the evaluation method.

## Pause and resume {#pause}

Neural-network (MLP) trainings can be paused: **Pause** stops at the end of the current epoch and keeps the exact state (weights, optimizer, random generator). **Resume training** continues exactly where it stopped and gives the same model as an uninterrupted run. A paused training can be downloaded with its checkpoint, so it can be resumed later, even after closing the tab: open the file with **Upload Checkpoint File**, set the same model, data, target and features, then **Resume training**. *Save a checkpoint file every … epochs*, next to the seed, also downloads a checkpoint at those exact epochs while the model trains (one file each time, for each fit of the model); the model trained is the same.

## Outputs {#outputs}

When the training finishes, the results show the metrics (with confidence intervals), the predictions and the charts of the model. The downloads are:

- **Model & weights (JSON)**: the fitted model, with its preprocessing, for the Predict page;
- the predictions (test or out-of-fold) as CSV, and **Outputs (JSON)**, which Visualize Data can draw;
- the metrics as CSV and as a **Metrics report (JSON)**, and a report in HTML or Markdown.

When the training dataset was made in [Preprocessing](#/docs/nocode/preprocess) (a new version, or a train / validation / test part), the model file keeps the preprocessing that made it, with the values its steps learned (means, medians, categories, bounds…, learned on the train part when the script splits). Nothing runs a second time: the training uses the dataset as it is. If you ran several scripts one after the other, the model keeps them all, in order. A script that combines several datasets cannot be kept: the results say so, and new data must then be prepared the same way before Predict.

Download what you want to keep: SpinoML keeps nothing after you close the tab.

## Metrics {#metrics}

Every metric SpinoML reports, with its formula, its range, the direction that is better and the library function it matches.

{{metrics}}
