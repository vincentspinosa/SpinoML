/**
 * Annex computations (Proving scientific accuracy §1): everything SpinoML computes that is not a
 * registry item (algorithm, operation, metric, chart) but needs its own proof — the MLP's
 * activations, initialisations, optimizers, losses and schedules, kernels, distances, tree
 * criteria, evaluation protocols, the random number generator, statistical tests, confidence
 * intervals, the CSV import, the formula engine, splits and model files.
 *
 * The lists are read from the code (parameter choices, the formula allowlist) wherever the code has
 * them, so a new option cannot appear without its entry. Protocols use a Record over the type, so a
 * new protocol does not compile without one.
 */
import { getAlgorithm } from "../models/registry";
import "../models/specs";
import type { ProtocolKind } from "../evaluation/protocol";
import { EXPRESSION_ALLOWLIST } from "../preprocessing/expression/parse";

export type AccuracyEngine = "preprocessing" | "models" | "predictions" | "visualization";

export interface AnnexItem {
  /** Unique id, "<component>.<name>" (e.g. "mlp-optimizer.adamw"). */
  id: string;
  label: string;
  engine: AccuracyEngine;
  /** The component used by `npm run accuracy -- --engine <engine> --component <component>`. */
  component: string;
  /** The reference it is compared with. */
  reference: string;
  /** How it is proven (Proving scientific accuracy §3). */
  proof: "closed-form" | "iterative" | "stochastic" | "property" | "file";
}

function choices(algorithm: string, param: string): string[] {
  const p = getAlgorithm(algorithm).params.find((x) => x.name === param);
  if (!p?.choices) throw new Error(`annex: ${algorithm}.${param} has no choices`);
  return p.choices.filter((c): c is string => typeof c === "string");
}

const PROTOCOLS: Record<ProtocolKind, string> = {
  holdout: "sklearn.model_selection.train_test_split",
  train_val_test: "sklearn.model_selection.train_test_split (twice)",
  kfold: "sklearn.model_selection.KFold",
  repeated_kfold: "sklearn.model_selection.RepeatedKFold",
  stratified_kfold: "sklearn.model_selection.StratifiedKFold",
  group_kfold: "sklearn.model_selection.GroupKFold",
  leave_one_out: "sklearn.model_selection.LeaveOneOut",
  leave_p_groups_out: "sklearn.model_selection.LeavePGroupsOut",
  temporal: "ordered hold-out (pandas sort + slice)",
  time_series_cv: "sklearn.model_selection.TimeSeriesSplit",
  predefined: "sklearn.model_selection.PredefinedSplit",
  none: "fit on every row (no split)",
};

export function annexItems(): AnnexItem[] {
  const out: AnnexItem[] = [];
  const add = (engine: AccuracyEngine, component: string, name: string, label: string, reference: string, proof: AnnexItem["proof"]) => out.push({ id: `${component}.${name}`, label, engine, component, reference, proof });

  // ── Model creation & training ─────────────────────────────────────────
  for (const a of choices("mlp", "hiddenActivation")) add("models", "mlp-activation", a, `Activation ${a} (value and derivative)`, "torch.nn.functional + torch.autograd", "closed-form");
  for (const i of choices("mlp", "init").filter((x) => x !== "auto")) add("models", "mlp-init", i, `Initialisation ${i}`, "torch.nn.init (distribution tests)", "stochastic");
  for (const o of choices("mlp", "optimizer")) add("models", "mlp-optimizer", o, `Optimizer ${o}`, "torch.optim", "iterative");
  for (const l of choices("mlp", "loss")) add("models", "mlp-loss", l, `Regression loss ${l} (value and gradient)`, "torch.nn.functional", "closed-form");
  for (const l of choices("mlp", "classificationLoss")) add("models", "mlp-loss", l, `Classification loss ${l} (value and gradient)`, "torch.nn.functional", "closed-form");
  for (const s of choices("mlp", "lrSchedule").filter((x) => x !== "none")) add("models", "mlp-schedule", s, `Learning-rate schedule ${s}`, "torch.optim.lr_scheduler", "closed-form");
  for (const [n, l] of [["dropout", "Dropout"], ["batch_norm", "Batch normalisation"], ["penalties", "L1 / L2 penalties"], ["early_stopping", "Early stopping"], ["class_weight", "Class weights"], ["end_to_end", "End-to-end training (same weights and batches)"]] as const) add("models", "mlp-training", n, l, "torch.nn / torch.optim", n === "dropout" ? "stochastic" : "iterative");
  for (const k of choices("svc", "kernel")) add("models", "kernel", k, `Kernel ${k}`, "sklearn.metrics.pairwise", "closed-form");
  for (const d of choices("knn_classifier", "metric")) add("models", "distance", d, `Distance ${d}`, "scipy.spatial.distance", "closed-form");
  for (const c of [...new Set([...choices("decision_tree_classifier", "criterion"), ...choices("decision_tree_regressor", "criterion")])]) add("models", "tree-criterion", c, `Tree criterion ${c}`, "sklearn.tree (impurity)", "closed-form");
  for (const s of choices("decision_tree_classifier", "splitter")) add("models", "tree-splitter", s, `Tree splitter ${s}`, "sklearn.tree", s === "random" ? "stochastic" : "iterative");
  for (const [k, ref] of Object.entries(PROTOCOLS)) add("models", "protocol", k, `Evaluation protocol ${k}`, ref, "property");
  add("models", "search", "grid", "Grid search", "sklearn.model_selection.GridSearchCV", "iterative");
  add("models", "search", "random", "Random search", "sklearn.model_selection.RandomizedSearchCV", "stochastic");
  for (const m of choices("calibrated", "method")) add("models", "calibration", m, `Calibration ${m}`, "sklearn.calibration.CalibratedClassifierCV", "iterative");
  add("models", "prng", "xoshiro256", "xoshiro256** output stream", "the authors' reference vectors (Blackman & Vigna)", "closed-form");
  add("models", "prng", "splitmix64", "SplitMix64 seeding", "the reference vectors (Vigna)", "closed-form");
  add("models", "prng", "jump", "Jump function (named streams)", "the reference jump polynomial", "closed-form");
  add("models", "prng", "uniformity", "Statistical quality of the stream", "statistical battery (SciPy)", "stochastic");
  add("models", "model-file", "save_load", "Save → load → predict", "bitwise identity", "file");
  add("models", "model-file", "independent_read", "Predictions recomputed from the file in Python", "NumPy / PyTorch", "file");
  add("models", "model-file", "checkpoint", "Pause → resume = uninterrupted training", "bitwise identity", "file");

  // ── Data preprocessing ────────────────────────────────────────────────
  for (const [n, l] of [["types", "Column types"], ["number_formats", "Decimal and thousands separators"], ["dates", "Dates"], ["missing_tokens", "Missing-value tokens"], ["encodings", "Text encodings"], ["round_trip", "Export → import round trip"]] as const) add("preprocessing", "import", n, `CSV import: ${l}`, "pandas.read_csv", "closed-form");
  for (const f of [...EXPRESSION_ALLOWLIST].sort()) add("preprocessing", "formula", f, `Formula function ${f}`, "numpy", "closed-form");
  for (const [n, l] of [["sizes", "Part sizes (rounding)"], ["stratification", "Stratified class counts"], ["disjoint", "Disjoint parts covering every row"], ["groups", "No group across parts"], ["temporal", "Temporal order"], ["seed", "Same seed, same split"], ["no_leakage", "Fitted steps learn from the training part only"]] as const) add("preprocessing", "splits", n, `Splits: ${l}`, "sklearn.model_selection / exact properties", "property");
  add("preprocessing", "pandas-export", "equivalence", "Exported pandas script = SpinoML result", "pandas (the exported script run in Python)", "closed-form");

  // ── Predictions: intervals, tests, flags ──────────────────────────────
  add("predictions", "intervals", "wilson", "Wilson confidence interval", "statsmodels proportion_confint(method='wilson')", "closed-form");
  add("predictions", "intervals", "bootstrap", "Bootstrap confidence interval", "scipy.stats.bootstrap (same resamples)", "stochastic");
  add("predictions", "intervals", "coverage", "Interval coverage by simulation", "simulation (binomial margin)", "stochastic");
  add("predictions", "tests", "mcnemar", "McNemar's test", "statsmodels mcnemar", "closed-form");
  add("predictions", "tests", "delong", "DeLong's test", "NumPy (Sun & Xu) and published examples", "closed-form");
  add("predictions", "tests", "paired_t", "Paired t-test", "scipy.stats.ttest_rel", "closed-form");
  add("predictions", "tests", "corrected_t", "Corrected resampled t-test (Nadeau–Bengio)", "NumPy formula", "closed-form");
  add("predictions", "tests", "wilcoxon", "Wilcoxon signed-rank test", "scipy.stats.wilcoxon", "closed-form");
  add("predictions", "tests", "calibration", "p-value calibration under the null", "simulation (KS uniformity)", "stochastic");
  add("predictions", "extrapolation", "ranges", "Feature-range flags", "numpy", "closed-form");
  add("predictions", "extrapolation", "mahalanobis", "Mahalanobis distance flags", "scipy.spatial.distance.mahalanobis + scipy.stats.chi2", "closed-form");
  add("predictions", "threshold", "binary", "Probability threshold", "numpy", "closed-form");
  for (const [n, l, ref] of [["erf", "Error function erf", "scipy.special.erf"], ["erfinv", "Inverse error function", "scipy.special.erfinv"], ["norm_ppf", "Normal quantile Φ⁻¹", "scipy.stats.norm.ppf"], ["t_cdf", "Student t distribution", "scipy.stats.t"], ["chi2_cdf", "χ² distribution", "scipy.stats.chi2"]] as const) add("predictions", "special-functions", n, l, ref, "closed-form");

  // ── Visualization ─────────────────────────────────────────────────────
  add("visualization", "display", "svg_values", "Exported SVG shows the computed values", "the chart's data (read back from the SVG)", "closed-form");
  return out;
}
