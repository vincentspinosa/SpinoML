# CalibratedClassifier

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`CalibratedClassifier` is the model `calibrated`: wraps a classifier and maps its scores to calibrated probabilities with Platt scaling or isotonic regression, fitted on held-out folds.

When the probabilities themselves matter (a risk, a price), and not only the class.

Matches `sklearn.calibration.CalibratedClassifierCV (sigmoid / isotonic, ensemble)`.

The base model's decision scores are used when it has them (logistic regression, gradient boosting), as in scikit-learn; otherwise its probabilities.

Task: Classification. Supports probabilities.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new CalibratedClassifier(params?: CalibratedClassifierParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **baseAlgorithm** (`"logistic_regression" | "random_forest_classifier" | "gradient_boosting_classifier" | "mlp"`; optional, default `"logistic_regression"`): The classifier whose scores are calibrated. In scikit-learn: `estimator`.
  - `"logistic_regression"`: `LogisticRegression`.
  - `"random_forest_classifier"`: `RandomForestClassifier`.
  - `"gradient_boosting_classifier"`: `GradientBoostingClassifier`.
  - `"mlp"`: `MLP`.
- **baseParams** (`Record<string, unknown> | string`; optional, default `"{}"`): The settings of the classifier inside: `{ C: 0.5 }`. The others keep their usual values. In scikit-learn: the parameters of `estimator`.
- **method** (`"sigmoid" | "isotonic"`; optional, default `"sigmoid"`): The shape of the correction. In scikit-learn: `method`.
  - `"sigmoid"`: Platt scaling: an S curve with 2 parameters. Works with few rows.
  - `"isotonic"`: A curve in steps that only goes up. More flexible, it needs more rows (about 1,000).
- **cvFolds** (`number`; optional, default `5`): Number of parts of the cross-validation that fits the calibration. A whole number ≥ 2. In scikit-learn: `cv`.
- **ensemble** (`boolean`; optional, default `true`): true: one model for each part, and their answers are averaged. false: one model on all the rows, calibrated with the predictions of the parts. In scikit-learn: `ensemble`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **base** (`string`): The classifier inside.
- **method** (`string`): The calibration.
  - `"sigmoid"`: Platt scaling.
  - `"isotonic"`: Isotonic regression.
- **ensemble** (`boolean`): Whether the models of the folds are averaged.
- **calibratedOutput** (`string`): What is calibrated.
  - `"decision"`: The decision scores of the classifier.
  - `"proba"`: Its probabilities.
- **members** (`number`): The number of models inside.
- **calibrators** (`unknown[][]`): The calibration of each model and class: `{ a, b }` for `"sigmoid"`, the number of steps of the curve, `{ thresholds }`, for `"isotonic"`.

## Example

```ts
import { CalibratedClassifier } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new CalibratedClassifier({ baseAlgorithm: "random_forest_classifier", method: "sigmoid" });
const result = await model.train("churned", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
