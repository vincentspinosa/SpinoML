SpinoML trains and evaluates machine-learning models in your browser, without writing code and without sending your data anywhere. This page walks through one complete project in five steps: prepare a dataset, train a model, use it on new rows, and download what you want to keep.

> [!WARNING]
> This walkthrough covers the simplest possible workflow. Every page offers much more: see the sections of this documentation for the details.

## 1. Download the tutorial dataset {#step-1}

{{tutorial-download}}

The tutorial dataset is the **Wisconsin Diagnostic Breast Cancer (WDBC)** data: 569 breast masses, each described by 30 features computed from a digitized image of a fine-needle aspirate (FNA). The features describe the cell nuclei in the image (radius, texture, perimeter, area, smoothness…, each as a mean, a standard error and a "worst" value). The `diagnosis` column says whether the mass is malignant (`M`) or benign (`B`); the first column is an ID.

Source: W. Wolberg, O. Mangasarian, N. Street and W. Street, *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine Learning Repository, 1993, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 2. Prepare the data {#step-2}

Open [Data → Import](#/data/import "new-tab") in a new tab (keep this page open to follow along), and import the file. Do the next steps in that same tab: your work lives in it until you close it.

1. On the **Import** view, choose the file. SpinoML detects the separator, the header, the number format and the column types, adds the dataset to the session, and lists what it found: check the findings.
2. Click **Switch to Preprocessing** and build the script:
   - **Delete ID column**: the step points at column 1, `id`;
   - **Min-max scale** (category *Normalization*), from 0 to 1 (its defaults): in its *Rules*, add a **Type** rule, which picks the numeric columns.
3. In the **Download section**, set *What to produce* to **Train – validation** (80 / 20 by default), tick *Stratify* and choose `diagnosis` in *Stratify by*.
4. Click **Run Script**, then **Download the 2 new Datasets** (the training and the validation files, as one ZIP or one by one).

The split is made before the steps that learn from the data: the scaling learns its minimum and maximum from the training part only, so nothing about the validation rows leaks into the model.

![The Preprocessing view with the tutorial script](img:start-2)

## 3. Train a model {#step-3}

In the tab where you prepared the data, click **Create & Train Models** in the header: the training and validation parts are there.

1. In **Model Creation**, choose the algorithm **Neural network (MLP)** and keep its default architecture, then click **Save and go to Train a Model**.
2. In **Train a Model**, choose `breast-cancer-dataset.csv — train` as the training dataset. (Starting from the downloaded file instead, for example in a new tab: *Import a file…*, or **Go to Import**, then **Back to Train with this dataset**.)
3. Set the *Column to predict (target)* to `diagnosis`. The task is detected as classification, here binary (two classes).
4. Click **Start Training**. When it finishes, download **Model & weights (JSON)**.

![Train with the MLP and its results](img:start-3)

## 4. Use the model on new rows {#step-4}

Still in the same tab, click **Predict** in the header:

1. Add the trained model: *A model trained in this session* lists it (in another tab, open the model file you downloaded).
2. Choose `breast-cancer-dataset.csv — validation` as the *Dataset to predict*. SpinoML checks that the model can read its columns.
3. Click **Make predictions**. As the dataset contains `diagnosis`, the metrics are computed too.

For binary classification, the confusion matrix and the ROC curve are the plots to look at first: click **Visualize Data** in the header, add a chart, and choose the model as its source.

![Predictions and metrics on the validation rows](img:start-4)

## 5. Download what you want to keep {#step-5}

SpinoML keeps nothing after you close the tab, so download what you want to keep, right where it was made:

- the processed dataset and the preprocessing script, on Preprocessing;
- the model configuration and the trained model, with its outputs and metrics report, on Create & Train Models;
- the predictions of each model, under the results on Predict;
- the plot, as PNG, SVG, PDF or CSV, on Visualize Data.

Each file can be uploaded again later on its page, in any browser, to continue your work.
