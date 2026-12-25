The **Predict** page runs one or several trained models on new rows, with the same checks for every model.


The predictions of each model are shown under the results, with a **Download** button.

## Loading models {#models}

Add any number of models:

- **A model trained in this session**, from the list;
- **trained model files** (`.json`, the *Model & weights (JSON)* of a training), with **Upload Trained Model(s) (JSON)**: several files can be chosen at once and are added one after another; a file that is not a trained model is reported, and the others are still added. A model file can also be dropped anywhere in the app.

## The data {#data}

Choose the *Dataset to predict* among the session's datasets, or *Import a new file…*, which goes through the Import page (same detection, and the import options remembered for the file) and comes back here.

## Schema check and extrapolation {#checks}

Before running, every model is checked against the data: the columns it needs must be present with a compatible type.

A model whose training data was made in Preprocessing keeps that preprocessing. It is applied **once**, never twice:

- rows already preprocessed by the same run (for example the test part of the script that made the training data) are used as they are;
- rows as imported (they still have columns the preprocessing removes or encodes, such as an ID column or a text column that is one-hot encoded) get the model's preprocessing, with the values learned at training, not new ones;
- rows that only have preprocessed columns (a processed file downloaded and imported again) are used as they are;
- when SpinoML cannot tell (scaling keeps the column names), the model asks: *As imported* or *Already preprocessed*. A model that cannot read the rows is listed with the reason and not run; the others still run.

After the run, rows outside the training data are flagged: values outside a feature's training range, or rows far from the training rows (Mahalanobis distance). Their predictions are extrapolations and deserve caution.

For binary classification, the probability threshold for the positive class can be set per model (0.5 by default).

## Results {#results}

**Make predictions** (or Ctrl/Cmd+Enter) runs every model on the same rows as one job. Each model gets a card with its predictions (downloadable as CSV), its extrapolation flags and, when the data contains the target column, its metrics. **Visualize these predictions** sends the model's outputs on these rows to Visualize Data as a source (confusion matrix, ROC curve, residuals… on the new rows); **Download Model Outputs (JSON)** saves them as a file that **Upload Model Outputs (JSON)** on Visualize Data opens again, in any session.

## Comparing models {#compare}

With two models or more and the target in the data:

- **Metrics side by side**: one row per metric, one column per model;
- **Sort Models by the metric:** puts the models in order on the metric you choose, with their rank (1st, 2nd…) on the table and on each model's card: the highest value first when higher is better, the lowest when lower is better. Equal values share a rank; a model without that metric comes last. *Share flagged as outliers* cannot sort models: no value is better than another;
- **Significance tests** for every pair of models, on the same rows:
  - classification: **McNemar**'s test on accuracy (the rows where one model is right and the other wrong), and **DeLong**'s test on the ROC AUC when both models give probabilities;
  - regression: the **paired t-test** and the **Wilcoxon signed-rank test** on the per-row absolute errors.

A small p-value says that the difference is larger than what chance would give on these rows. Two models that do not predict the same target, the same classes or the same rows are not compared, and the reason is shown.

Every metric in the performance report is explained in [Train Model](#/docs/nocode/train#metrics).
