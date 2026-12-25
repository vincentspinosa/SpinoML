/**
 * Documented differences from the reference implementations (engines plan 9.1, M-G2), as data.
 * Two kinds:
 * - "divergence": the option exists, but results differ from the reference in a stated way;
 * - "not_supported": a reference option SpinoML does not offer (refused, never approximated).
 * Every id must be a registered algorithm / operation / metric (checked by a test).
 */
export type ValidationArea = "algorithm" | "operation" | "metric" | "chart" | "annex";
export interface Divergence {
  kind: "divergence" | "not_supported";
  topic: string;
  detail: string;
}

const PRNG = (what: string): Divergence => ({
  kind: "divergence",
  topic: "Random numbers",
  detail: `${what} use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.`,
});
const TREE_RANDOM = PRNG("Random feature subsets and the random splitter");
const TREE_TIES: Divergence = { kind: "divergence", topic: "Equal impurity decreases", detail: "Splits whose impurity decreases agree to 1e-12 (relative) are treated as equal and the first one found is kept, and a decrease within 1e-12 of the parent impurity's rounding counts as 0. scikit-learn compares the rounded floats and draws the feature order at random, so on exact ties the chosen split (not the fit quality) can differ. The absolute-error criterion is verified against an exact-arithmetic CART." };
const TREE_NS: Divergence[] = [
  { kind: "not_supported", topic: "Sample weights with cost-complexity pruning", detail: "Sample weights combined with ccp_alpha > 0 are refused." },
  { kind: "not_supported", topic: "Weighted absolute-error and Poisson criteria", detail: "Sample weights combined with the absolute_error or poisson criterion are not offered (scikit-learn's weighted median / weighted Poisson are not reproduced)." },
];

export const DIVERGENCES: Record<ValidationArea, Record<string, Divergence[]>> = {
  algorithm: {
    decision_tree_regressor: [TREE_RANDOM, TREE_TIES, ...TREE_NS],
    decision_tree_classifier: [TREE_RANDOM, TREE_TIES],
    random_forest_regressor: [PRNG("Bootstrap samples and random feature subsets"), TREE_TIES, ...TREE_NS],
    random_forest_classifier: [PRNG("Bootstrap samples and random feature subsets"), TREE_TIES],
    gradient_boosting_regressor: [
      PRNG("Row subsampling and random feature subsets"),
      { kind: "divergence", topic: "Equal split gains", detail: "Splits whose Friedman gains agree to 1e-12 (relative) are treated as equal and the first one (feature order, then threshold) is kept, as scikit-learn's first-maximum rule does on exact ties; scikit-learn compares the rounded floats, so on such near-ties the two can choose different splits. Verified against an exact-arithmetic reimplementation of scikit-learn's boosting (tests/accuracy/models/gradient_boosting_regressor)." },
      { kind: "not_supported", topic: "Sample weights with other losses", detail: "Sample weights are supported with the squared-error loss only." },
      { kind: "not_supported", topic: "Cost-complexity pruning", detail: "ccp_alpha is not offered for boosting trees." },
    ],
    gradient_boosting_classifier: [PRNG("Row subsampling and random feature subsets"), { kind: "divergence", topic: "Equal split gains", detail: "Splits whose Friedman gains agree to 1e-12 (relative) are treated as equal and the first one is kept; scikit-learn compares the rounded floats, so on such near-ties the two can choose different splits." }, { kind: "not_supported", topic: "Cost-complexity pruning", detail: "ccp_alpha is not offered for boosting trees." }],
    kmeans: [PRNG("k-means++ seeding"), { kind: "not_supported", topic: "Sample weights", detail: "Weighted k-means is not offered." }],
    agglomerative: [
      { kind: "divergence", topic: "Equal merge distances", detail: "Ties are merged in a fixed SpinoML order; scikit-learn's heap order is not reproduced, so trees can differ when distances are exactly equal." },
      { kind: "not_supported", topic: "Precomputed or callable affinity / connectivity", detail: "Only the built-in metrics and the k-nearest-neighbours connectivity are offered." },
    ],
    pca: [{ kind: "not_supported", topic: "Randomized / ARPACK solvers", detail: "Only the full SVD solver is offered (exact, slower on very wide data)." }],
    knn_regressor: [
      { kind: "divergence", topic: "Equal distances", detail: "When neighbours are at exactly the same distance, which ones are kept can differ from scikit-learn." },
      { kind: "not_supported", topic: "Haversine / Mahalanobis / callable metrics", detail: "Minkowski, Euclidean, Manhattan, Chebyshev and cosine only." },
    ],
    knn_classifier: [
      { kind: "divergence", topic: "Equal distances", detail: "When neighbours are at exactly the same distance, which ones are kept can differ from scikit-learn." },
      { kind: "not_supported", topic: "Haversine / Mahalanobis / callable metrics", detail: "Minkowski, Euclidean, Manhattan, Chebyshev and cosine only." },
    ],
    logistic_regression: [
      { kind: "divergence", topic: "Optimizer path", detail: "L-BFGS iterates differ from SciPy's L-BFGS-B: at the default tolerance coefficients agree to about 1e-4 and predicted labels match; tighten tol for closer agreement." },
      { kind: "divergence", topic: "Ill-conditioned data", detail: "When the objective stops decreasing in float64 before the gradient reaches tol (unscaled features, weak regularization), the L2 fit is finished with gradient-only Newton steps, so it lands on the optimum (to 1e-13 in probability on unscaled breast_cancer and wine) where SciPy's L-BFGS-B, used by scikit-learn, stops short of it (2e-4 and 1e-3 there). On digits (650 parameters) the result is 4.5e-6 from the exact optimum (scikit-learn: 1.3e-5). Verified against the exact optimum (Newton; L-BFGS-B and active-set Newton for L1 / elastic net), not against scikit-learn's stopped solution." },
      { kind: "not_supported", topic: "liblinear / sag / saga solvers", detail: "L-BFGS (L2 / none) and proximal gradient (L1 / elastic net) only." },
    ],
    lasso: [PRNG("selection=random coordinate order"), { kind: "not_supported", topic: "Gap-safe screening, sparse and multi-task variants", detail: "Dense coordinate descent only." }],
    elastic_net: [PRNG("selection=random coordinate order"), { kind: "not_supported", topic: "Gap-safe screening, sparse and multi-task variants", detail: "Dense coordinate descent only." }],
    mlp: [PRNG("Weight initialization, shuffling and dropout masks"), { kind: "divergence", topic: "Reference", detail: "Compared with PyTorch on identical initial weights and batches; with SpinoML's own initialization results are reproducible but not equal to a PyTorch run with the same seed." }, { kind: "divergence", topic: "Convex cases", detail: "Without hidden layers the full-batch L-BFGS fit is a ridge or L2 logistic regression, compared with scikit-learn's exact solution; the two optimizers stop at different points of the same optimum, so parity is to 1e-4." }],
    gaussian_mixture: [PRNG("Initialization"), { kind: "divergence", topic: "AIC / BIC", detail: "Computed from the lower bound at the last EM step; scikit-learn's aic(X) / bic(X) re-score X, which differs slightly." }],
    isolation_forest: [
      PRNG("Sub-sampling and random splits"),
      { kind: "divergence", topic: "Constant features", detail: "Each split draws its feature among the features that are not constant in the node, and a node becomes a leaf only when every feature is constant. scikit-learn's ExtraTreeRegressor draws among all features and moves on when it draws a constant one. Scores are compared statistically (3 000 trees, tolerance 0.015)." },
    ],
    svc: [{ kind: "divergence", topic: "Iteration cap", detail: "With no iteration limit, the SMO solver stops after libsvm's cap (max(10⁷, 100·n) iterations), keeps the current solution and reports non-convergence, as libsvm does (scikit-learn warns)." }],
    svr: [{ kind: "divergence", topic: "Iteration cap", detail: "With no iteration limit, the SMO solver stops after libsvm's cap (max(10⁷, 100·n) iterations), keeps the current solution and reports non-convergence, as libsvm does (scikit-learn warns)." }],
  },
  operation: {
    normalize_rows: [{ kind: "divergence", topic: "Missing cells", detail: "A missing cell stays missing and the norm is taken over the present cells of the row (as the row aggregates skip them). scikit-learn's Normalizer refuses missing values." }],
    quantile_transform: [{ kind: "divergence", topic: "Quantile levels", detail: "Quantiles are taken at the exact levels i / (n_quantiles − 1). scikit-learn computes the levels as linspace(0, 100, n) / 100, whose rounding moves quantiles off tied values: on tied data its result can differ from the exact one by half a quantile step." }],
    binning: [{ kind: "divergence", topic: "Quantile edges", detail: "Quantile edges are taken at the exact levels e / n and only repeated edges are removed. scikit-learn's percentile levels carry rounding noise, and it drops bins narrower than 1e-8 in absolute terms, which merges every bin of data measured on a 1e-9 scale. Uniform edges and the bin assignment (searchsorted, right) are scikit-learn's." }],
    outliers_multivariate: [{ kind: "divergence", topic: "LOF ties", detail: "Neighbours at the same distance are taken in row order (lower row first). scikit-learn leaves the choice among tied neighbours unspecified, so LOF values can differ on data with many equal distances." }],
    outliers_multivariate_remove: [{ kind: "divergence", topic: "LOF ties", detail: "Neighbours at the same distance are taken in row order (lower row first). scikit-learn leaves the choice among tied neighbours unspecified." }],
    impute_knn: [{ kind: "divergence", topic: "Distances", detail: "Neighbours are ranked by the exact distance, ties in row order. scikit-learn ranks by rounded distances, so two donors at the same decimal distance can be ranked the other way round." }],
    melt_longer: [{ kind: "divergence", topic: "Row order", detail: "Each input row's values are kept together (row by row). pandas.melt lists one column after the other; the rows are the same." }],
    join: [{ kind: "divergence", topic: "Key of right-only rows", detail: "With different key names, a row that only the other dataset has fills this dataset's key columns with its key; pandas.merge leaves them missing. pandas also sorts the keys of a full join; SpinoML keeps this dataset's order, then the other's unmatched rows." }],
    sample_rows: [{ kind: "divergence", topic: "Sample size", detail: "A fraction is turned into a count by rounding halves up (0.25 × 10 rows → 3). pandas rounds halves to even (→ 2)." }],
    cumulative: [{ kind: "divergence", topic: "Missing values", detail: "A missing value stays missing for every statistic, and the running statistics continue from the present values. pandas expanding().mean() shows the running mean on a missing row instead." }],
    diff: [{ kind: "divergence", topic: "Change relative to 0", detail: "A relative change from 0 is missing (it is not a number). pandas pct_change gives ±inf, or NaN for 0 / 0." }],
    split_train_test: [{ kind: "divergence", topic: "Partition sizes", detail: "Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn." }],
    split_train_val_test: [{ kind: "divergence", topic: "Partition sizes", detail: "Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn." }],
    split_temporal: [{ kind: "divergence", topic: "Partition sizes", detail: "Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn." }],
    outliers_remove_rows: [{ kind: "divergence", topic: "z rule", detail: "The z rule divides by the sample standard deviation (ddof 1), as Iglewicz and Hoaglin; scipy.stats.zscore uses the population one (ddof 0) by default, so its z values are larger by √(n / (n − 1))." }],
    outliers: [{ kind: "divergence", topic: "z rule", detail: "The z rule divides by the sample standard deviation (ddof 1), as Iglewicz and Hoaglin; scipy.stats.zscore uses the population one (ddof 0) by default, so its z values are larger by √(n / (n − 1))." }],
    scale_minmax: [
      { kind: "divergence", topic: "Very small ranges", detail: "scikit-learn treats a feature whose range is below 10·ε (about 2.2e-15, an absolute threshold) as constant; SpinoML scales every non-zero range, so features measured in very small units keep their spread. Verified against exact rational arithmetic (tests/accuracy/preprocessing/normalization/scale_minmax.test.ts)." },
      { kind: "divergence", topic: "Rounding", detail: "SpinoML computes low + (x − min)·(high − low)/(max − min); scikit-learn computes x·scale + min_, which loses precision when |x| is much larger than the range. Where the two differ by more than 1e-12, SpinoML is the one within 1e-12 of the exact rational result (2 816 of the fuzzing values)." },
    ],
  },
  metric: {
    r2: [{ kind: "divergence", topic: "Constant target", detail: "Undefined (no value) when every true value is equal: R² divides by their variance. scikit-learn returns 0, or 1 for perfect predictions (force_finite=True)." }],
    adjusted_r2: [{ kind: "divergence", topic: "Constant target", detail: "Undefined when every true value is equal, as R²." }],
    explained_variance: [{ kind: "divergence", topic: "Constant target", detail: "Undefined when every true value is equal (also with a single row). scikit-learn returns 0, or 1 for perfect predictions (force_finite=True)." }],
    average_precision: [{ kind: "divergence", topic: "No positive row", detail: "Undefined (no value) when the true labels hold no positive. scikit-learn's average_precision_score returns 0 there while warning that the result is meaningless." }],
    roc_auc_ovr: [{ kind: "divergence", topic: "Classes absent from y", detail: "Averaged over the classes present in the true labels. scikit-learn refuses (the number of classes in y_true must equal the number of probability columns)." }],
    roc_auc_ovr_weighted: [{ kind: "divergence", topic: "Classes absent from y", detail: "Averaged over the classes present in the true labels, weighted by their counts. scikit-learn refuses when a class is absent." }],
    roc_auc_ovo: [{ kind: "divergence", topic: "Classes absent from y", detail: "Averaged over the pairs of classes present in the true labels (scikit-learn's formula). scikit-learn refuses when a class is absent." }],
    roc_auc_ovo_weighted: [{ kind: "divergence", topic: "Classes absent from y", detail: "Averaged over the pairs of classes present in the true labels, weighted by their share of rows. scikit-learn refuses when a class is absent." }],
    precision_macro: [{ kind: "divergence", topic: "Classes", detail: "Computed over the model's classes (labels = 0 … k − 1), as scikit-learn with labels given: a class absent from both the truth and the predictions counts 0 in the macro average. Without labels, scikit-learn averages over the classes present." }],
    recall_macro: [{ kind: "divergence", topic: "Classes", detail: "Computed over the model's classes (labels = 0 … k − 1), as scikit-learn with labels given." }],
    f1_macro: [{ kind: "divergence", topic: "Classes", detail: "Computed over the model's classes (labels = 0 … k − 1), as scikit-learn with labels given." }],
    ece: [{ kind: "divergence", topic: "Bin edges", detail: "Bins are [b/M, (b+1)/M), the last one closed, and a confidence is placed by its exact value: the double 0.3 is just below 3/10, so it falls in bin 2 of 10, as in scikit-learn's calibration_curve (a plain floor(0.3·10) would give 3). Verified against exact rational arithmetic." }],
    mce: [{ kind: "divergence", topic: "Bin edges", detail: "Same bins as the ECE: [b/M, (b+1)/M), confidences placed by their exact value." }],
    mape: [{ kind: "divergence", topic: "Units", detail: "Reported in percent (scikit-learn's mean_absolute_percentage_error returns a fraction: 0.12 there is 12 here)." }],
    anomaly_average_precision: [{ kind: "divergence", topic: "No outlier in the truth", detail: "Undefined (no value) when the true labels hold no outlier. scikit-learn's average_precision_score returns 0 there while warning that the result is meaningless." }],
  },
  // Annex computations (src/validation/annex.ts), keyed by their annex id.
  chart: {
    histogram: [{ kind: "divergence", topic: "Bin count", detail: "The Freedman–Diaconis bin count (numpy's \"fd\" rule) is kept between 1 and 100 bins; numpy does not cap it." }],
    violin: [{ kind: "divergence", topic: "Bandwidth", detail: "Scott's rule is 1.06·σ·n^(−1/5) and Silverman's 0.9·min(σ, IQR/1.34)·n^(−1/5) (σ when the IQR is 0), the textbook rules; scipy's gaussian_kde uses n^(−1/5)·σ and (3n/4)^(−1/5)·σ. A group with fewer than 2 values or no spread gets bandwidth 1." }],
    kde: [{ kind: "divergence", topic: "Bandwidth", detail: "Scott's rule is 1.06·σ·n^(−1/5) and Silverman's 0.9·min(σ, IQR/1.34)·n^(−1/5) (σ when the IQR is 0), the textbook rules; scipy's gaussian_kde uses n^(−1/5)·σ and (3n/4)^(−1/5)·σ. A group with fewer than 2 values or no spread gets bandwidth 1." }],
    hexbin: [{ kind: "divergence", topic: "Lattice", detail: "Pointy-top hexagons on the axes scaled to [0, 1], gridSize hexagons across (each point counted in its nearest hexagon); matplotlib's hexbin uses another lattice, so the cells differ while each count is exact for its own lattice." }],
    dendrogram: [{ kind: "divergence", topic: "Equal heights", detail: "When two merges have exactly the same height (duplicate rows, tied distances), they can be made in another order than scipy's linkage, giving an equally valid tree drawn differently." }],
    correlation_heatmap: [{ kind: "divergence", topic: "Columns", detail: "The matrix covers the selected numeric columns in dataset order; a column without any number is left out. Pearson r uses corrected two-pass sums, so nearly constant columns keep full precision (pandas loses them to cancellation)." }],
    learning_curve: [
      { kind: "divergence", topic: "One class", detail: "A classification training part with a single class is refused (the point is left out with the reason); scikit-learn fits some models (Gaussian naive Bayes, k-NN) on it." },
      { kind: "divergence", topic: "One split", detail: "With one split (a hold-out), the spread shown is 0; the sample standard deviation of one score is undefined." },
    ],
    validation_curve: [{ kind: "divergence", topic: "One split", detail: "With one split (a hold-out), the spread shown is 0; the sample standard deviation of one score is undefined." }],
    importances: [{ kind: "divergence", topic: "Tree importances", detail: "Impurity importances follow scikit-learn's definition on SpinoML's own tree. When two features split a node equally well, scikit-learn picks one at random and SpinoML the first, so the importances of tied features can differ from scikit-learn's." }],
    staged_curve: [{ kind: "divergence", topic: "Tied splits", detail: "The stages are SpinoML's own trees; scikit-learn breaks tied splits at random, so a later stage of its model can differ on ties." }],
    scatter_trend: [{ kind: "divergence", topic: "LOWESS with tied x", detail: "When x values are tied at the edge of a point's neighbourhood, statsmodels and SpinoML can include different tied points, which changes the curve slightly there." }],
  },
  annex: {
    "special-functions.t_cdf": [{ kind: "divergence", topic: "Reference", detail: "Compared with the exact values (mpmath, 50 digits), not SciPy, whose own t quantile is off by up to 2e-11 (df = 1: tan(0.475π) = 12.706204736174705, scipy.stats.t.ppf gives 12.706204736432095). For df ≥ 30 the incomplete beta uses Didonato & Morris's BGRAT expansion (TOMS 708), as Boost does." }],
    "kernel.rbf": [{ kind: "divergence", topic: "Squared distance", detail: "‖x − y‖² is summed from the differences; libsvm (scikit-learn's SVC / SVR) expands it as x² + y² − 2x·y, which loses digits on large-valued features. Verified against the definition evaluated with math.fsum." }],
    "distance.cosine": [{ kind: "divergence", topic: "Zero vector", detail: "A zero vector has similarity 0 with every vector (distance 1) and distances are clipped to [0, 2], as sklearn.metrics.pairwise.cosine_distances; scipy.spatial.distance.cosine returns NaN for a zero vector." }],
    "mlp-schedule.cosine": [{ kind: "divergence", topic: "After T_max", detail: "The rate stays at eta_min once T_max epochs have passed; torch's CosineAnnealingLR keeps following the cosine and rises again." }],
    "mlp-schedule.plateau": [{ kind: "divergence", topic: "Monitored loss", detail: "torch's ReduceLROnPlateau defaults (mode min, relative threshold 1e-4, cooldown 0, min_lr 0, eps 1e-8) on the epoch's monitored loss: the validation loss when there is a validation part, else the training loss." }],
    "mlp-loss.focal": [{ kind: "not_supported", topic: "With label smoothing", detail: "Focal loss cannot be combined with label smoothing (refused): torchvision's sigmoid_focal_loss defines no smoothed form." }],
    "formula.round": [{ kind: "divergence", topic: "Halves", detail: "round(x, d) rounds halves away from zero on the decimal value as typed (2.345 → 2.35), not half to even on the binary value as numpy.round (2.345 → 2.34 or 2.35 depending on its binary expansion)." }],
    "formula.mod": [{ kind: "divergence", topic: "Division by 0", detail: "mod(x, 0) is missing; numpy.mod returns NaN with a warning (missing here too) and Python's % raises." }],
    "tests.wilcoxon": [{ kind: "divergence", topic: "Exact or approximate", detail: "Zero differences are dropped, then the exact null distribution is used when n ≤ 50 without tied ranks, otherwise the normal approximation with the tie correction (as R's wilcox.test). scipy.stats.wilcoxon (1.13, method 'auto') uses the approximation whenever there are zeros and the no-ties exact distribution even with tied ranks." }],
    "tests.delong": [{ kind: "divergence", topic: "Zero variance", detail: "When the variance of the AUC difference is 0 (identical or perfectly separating scores) z and the p-value are undefined, not z = 0 and p = 1." }],
    "tests.paired_t": [{ kind: "divergence", topic: "Zero variance", detail: "Undefined when the differences have zero variance; scipy.stats.ttest_rel returns ±inf (p 0) or NaN." }],
    "tests.mcnemar": [{ kind: "divergence", topic: "No discordant pairs", detail: "The χ² form is undefined when b + c = 0 (statsmodels divides by 0); the exact form gives p = 1." }],
    "extrapolation.mahalanobis": [{ kind: "divergence", topic: "Singular covariance", detail: "When the training covariance is numerically singular (redundant features), a ridge (1e-10 × mean variance, ×10 until positive definite) is added to its diagonal and reported; distances are then accurate to about the remaining condition number × ε (compared at 1e-5 with the exact value)." }],
    "intervals.bootstrap": [{ kind: "divergence", topic: "BCa, constant jackknife", detail: "When every leave-one-out statistic is equal (a median of data with many ties, say), the BCa acceleration is 0/0: SpinoML takes â = 0; scipy.stats.bootstrap returns whatever sign and size the rounding of the jackknife mean gives (|â| up to about 1/(6√n))." }],
    "import.types": [{ kind: "divergence", topic: "Boolean columns", detail: "A column whose values are all boolean tokens (true/false, yes/no, t/f, y/n, 1/0, any case) is Boolean; pandas.read_csv reads 1/0 as integers and yes/no as text." }],
    "import.missing_tokens": [
      { kind: "divergence", topic: "Empty text", detail: "In a Text column an empty field is empty text, not a missing value (P-01); a column without any value is a Text column. pandas reads both as missing (NaN)." },
      { kind: "divergence", topic: "Empty lines", detail: "A line whose fields are all empty (\",,,\") is skipped like a blank line; pandas keeps it as a row of missing values. The exported pandas code reproduces SpinoML's reading." },
      { kind: "divergence", topic: "Tokens", detail: "The missing-value tokens are \"\", NA, N/A, NaN, nan, null, - and ? (editable); pandas' default list differs (no - or ?, but None, NULL, #N/A…). The comparison passes SpinoML's tokens to pandas." },
    ],
    "mlp-training.class_weight": [{ kind: "divergence", topic: "Dictionary", detail: "A class-weight dictionary must give a weight for every class; sklearn's compute_class_weight gives the classes it does not list a weight of 1." }],
    "tree-splitter.best": [{ kind: "divergence", topic: "Thresholds", detail: "Thresholds are float64 midpoints; scikit-learn casts features to float32. Training rows fall in the same leaves (compared there); an unseen value within float32 rounding of a threshold may fall on the other side." }],
    "tree-criterion.poisson": [{ kind: "not_supported", topic: "Targets", detail: "A target with negative values or a non-positive sum is refused, as scikit-learn." }],
  },
};

export function divergencesFor(area: ValidationArea, id: string): Divergence[] {
  return DIVERGENCES[area][id] ?? [];
}
