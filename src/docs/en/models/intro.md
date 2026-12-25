A model is an algorithm with its parameters. You choose and configure it in **Model Creation** (Create & Train Models), before training it in **Train a Model**. No dataset is needed to create a model.

## Choosing a task and an algorithm {#task}

*What do you want to predict?* sets the task:

- **A number**: regression;
- **A category**: classification; **A yes/no question**: binary classification (two classes);
- **No target**: clustering, anomaly detection and dimensionality reduction (PCA).

The model list then shows only the models that fit the answer (*Show all models* lists every one), and each algorithm's page below says what it fits and which library it matches. In Train a Model, the target offered follows the answer; when the task is not set, it is proposed from the target's type and values, and you can override it.

## Parameters {#parameters}

Each algorithm shows its main parameters by default; **Show … more parameters**, under them, shows all of them. Every parameter has the reference library's default, its allowed range, and its own entry on the algorithm's page. A parameter that only applies with another setting (for example a solver option) appears when it applies. The form starts from the values you used last time; **Reset to default** goes back to these defaults.

## Save Model {#save-model}

**Download Model**, in Model Creation, writes the model's configuration (the algorithm and its parameters) to a file, to train it later or on another dataset. The target, the features and the evaluation method belong to the training: **Download Training Configuration**, in Train a Model, saves them.

## Advanced: hyperparameter search {#search}

*Advanced: hyperparameter search*, in Train a Model, tries several values of the parameters (every combination, or random candidates) with cross-validation, and reports the score of each combination. The best configuration can be used as the model.

## The algorithms {#algorithms}

{{model-list}}
