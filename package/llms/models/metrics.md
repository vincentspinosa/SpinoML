# Metrics

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Metrics

Every metric SpinoML computes, with its formula, its range, the direction that is better, and the library function it matches. `listMetrics()` gives the same list in code.

```ts
import { listMetrics } from "spinoml";

const metrics = listMetrics("binary");
console.log(metrics.map((metric) => metric.label));
```

- `mae` (Mean absolute error): lower is better; range [0, ∞), 0 best; `mean |y − ŷ|`; as sklearn mean_absolute_error.
- `mse` (Mean squared error): lower is better; range [0, ∞), 0 best; `mean (y − ŷ)²`; as sklearn mean_squared_error.
- `rmse` (Root mean squared error): lower is better; range [0, ∞), 0 best; `√(mean (y − ŷ)²)`; as sklearn root_mean_squared_error.
- `r2` (R²): higher is better; range (−∞, 1], 1 best; `1 − Σ(y − ŷ)² / Σ(y − ȳ)²`; as sklearn r2_score.
- `median_absolute_error` (Median absolute error): lower is better; range [0, ∞); `median |y − ŷ|`; as sklearn median_absolute_error.
- `max_error` (Maximum error): lower is better; range [0, ∞); `max |y − ŷ|`; as sklearn max_error.
- `mape` (Mean absolute percentage error (%)): lower is better; range [0, ∞) %; `100 · mean |y − ŷ| / max(|y|, ε)`; as sklearn mean_absolute_percentage_error × 100. In percent (sklearn returns a fraction). Very large as soon as a true value is near 0: read the mean absolute error then.
- `accuracy` (Accuracy): higher is better; range [0, 1]; `share of correct predictions`; as sklearn accuracy_score.
- `balanced_accuracy` (Balanced accuracy): higher is better; range [0, 1]; `mean of per-class recall (classes present in y)`; as sklearn balanced_accuracy_score.
- `precision` (Precision (class 1)): higher is better; range [0, 1]; `TP / (TP + FP)`; as sklearn precision_score (average='binary'). Positive class = the second label (class id 1). Undefined ratios count as 0, as sklearn.
- `precision_macro` (Precision (macro)): higher is better; range [0, 1]; `precision per class, unweighted mean`; as sklearn precision_score(average='macro').
- `precision_weighted` (Precision (weighted)): higher is better; range [0, 1]; `precision per class, mean weighted by support`; as sklearn precision_score(average='weighted').
- `recall` (Recall (class 1)): higher is better; range [0, 1]; `TP / (TP + FN)`; as sklearn recall_score (average='binary'). Positive class = the second label (class id 1). Undefined ratios count as 0, as sklearn.
- `recall_macro` (Recall (macro)): higher is better; range [0, 1]; `recall per class, unweighted mean`; as sklearn recall_score(average='macro').
- `recall_weighted` (Recall (weighted)): higher is better; range [0, 1]; `recall per class, mean weighted by support`; as sklearn recall_score(average='weighted').
- `f1` (F1 (class 1)): higher is better; range [0, 1]; `2PR / (P + R) of the positive class`; as sklearn f1_score (average='binary'). Positive class = the second label (class id 1). Undefined ratios count as 0, as sklearn.
- `f1_macro` (F1 (macro)): higher is better; range [0, 1]; `f1 per class, unweighted mean`; as sklearn f1_score(average='macro').
- `f1_weighted` (F1 (weighted)): higher is better; range [0, 1]; `f1 per class, mean weighted by support`; as sklearn f1_score(average='weighted').
- `mcc` (Matthews correlation): higher is better; range [−1, 1]; `binary: (TP·TN − FP·FN)/√(…); multiclass: Gorodkin R_K`; as sklearn matthews_corrcoef.
- `log_loss` (Log loss): lower is better; range [0, ∞); `−mean log p(true class)`; as sklearn log_loss.
- `brier` (Brier score): lower is better; range [0, 1]; `mean (p₁ − y)²`; as sklearn brier_score_loss.
- `roc_auc` (ROC AUC): higher is better; range [0, 1], 0.5 = chance; `P(score of a positive > score of a negative)`; as sklearn roc_auc_score.
- `average_precision` (Average precision): higher is better; range [0, 1]; `Σ (R_n − R_{n−1}) P_n`; as sklearn average_precision_score.
- `roc_auc_ovr` (ROC AUC (one-vs-rest, macro)): higher is better; range [0, 1]; `mean over classes of AUC(class vs rest)`; as sklearn roc_auc_score(multi_class='ovr', average='macro').
- `ece` (Expected calibration error): lower is better; range [0, 1], 0 best; `Σ_b (n_b/n) |mean(correct)_b − mean(confidence)_b|, 10 equal-width bins`; as Guo et al. (2017); binary: class-1 probability vs y.
- `silhouette` (Silhouette): higher is better; range [−1, 1]; `mean (b − a) / max(a, b)`; as sklearn silhouette_score.
- `davies_bouldin` (Davies–Bouldin): lower is better; range [0, ∞), 0 best; `mean max (s_i + s_j)/d_ij`; as sklearn davies_bouldin_score.
- `ari` (Adjusted Rand index): higher is better; range [−0.5, 1]; `chance-adjusted pair agreement`; as sklearn adjusted_rand_score.
- `anomaly_roc_auc` (ROC AUC (outlier scores)): higher is better; range [0, 1]; `AUC of the anomaly score against the outlier label`; as sklearn roc_auc_score.
- `outlier_share` (Share flagged as outliers): neither direction is better; range [0, 1]; `share of rows predicted −1`; as —.

## listMetrics

Gives every metric, or those of one task, with its formula, its range and which values are better.

Signature:
```ts
function listMetrics(task?: MetricTask): MetricInfo[];
```

Parameters:
- **task** (`"regression" | "binary" | "multiclass" | "clustering" | "anomaly"`; optional): Only the metrics of this task. Without it: every metric.
  - `"regression"`: The target is a quantity.
  - `"binary"`: The target has two classes.
  - `"multiclass"`: The target has three classes or more.
  - `"clustering"`: No target: the model makes groups of rows.
  - `"anomaly"`: No target: the model finds unusual rows.

Returns:
- **result** (`MetricInfo[]`): The metrics.
  - **metricId** (`string`): Its id, as in `result.summary`.
  - **label** (`string`): Its name, to show.
  - **meaning** (`string`): How to read it, in one sentence.
  - **formula, range, reference** (`string`): Its formula, its range and the library function it was tested against.
  - **note** (`string | null`): What to know.
  - **tasks** (`MetricTask[]`): The tasks it applies to.
    - `"regression"`: The target is a quantity.
    - `"binary"`: The target has two classes.
    - `"multiclass"`: The target has three classes or more.
    - `"clustering"`: No target: the model makes groups of rows.
    - `"anomaly"`: No target: the model finds unusual rows.
  - **direction** (`"higher" | "lower" | "none"`): Which values are better.
    - `"higher"`: A larger value is better.
    - `"lower"`: A smaller value is better.
    - `"none"`: Neither: the metric only describes.

Example:
```ts
import { listMetrics } from "spinoml/models";

const regressionMetrics = listMetrics("regression");
console.log(regressionMetrics.map((metric) => [metric.label, metric.formula]));
```
