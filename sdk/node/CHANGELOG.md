# Changelog

Every version of the `spinoml` npm package (SpinoML NodeJS). The versions follow [semantic versioning](https://semver.org), independently of the No-Code website's version.

## 0.1.2 — 2026-12-26

- **Packaging:** the TypeScript type declarations are back in the package (0.1.1 was published without them, so TypeScript and editors found no types). `npm publish` now always rebuilds the package with its declarations first. The code and the engine are the same as 0.1.1.

## 0.1.1 — 2026-12-26

Corrections found by the new completeness tests of the accuracy suite. The engine is the website's, so the same corrections apply to SpinoML No-Code.

- **Metrics:** a probability or score that is NaN or infinite (for example from a model that diverged) no longer makes the AUC metrics run forever: rows with a non-finite value are left out of every metric, with a note. MAPE now follows its documented formula, `100 · mean |y − ŷ| / max(|y|, ε)`, for true values below 2.2e-16.
- **Feature selection:** the univariate F-tests refuse missing values, as χ² and mutual information already did (their p-values counted the incomplete rows), and need at least 3 training rows.
- **Very large and very small values:** linear and ridge regression, the ridge diagnostics, PCA, logistic regression (L2 or no penalty) and Pearson's r no longer overflow or underflow for values beyond about 1e±100: the data are scaled by an exact power of two first. Results on ordinary data are unchanged.
- **Clear refusals instead of a silent or unclear result:** `date_parts` with no part, `row_aggregate` with no statistic, `text_split_part` with part 0, `split_temporal` with validation + test ≥ 1, Box-Cox with an estimated λ on a constant column, a quantile transform with one training value, PCA features with a variance fraction of 0 or 1 (now strictly between 0 and 1, as scikit-learn), Gaussian naive Bayes with a variance of 0 or a wrong number of priors, and a Gaussian mixture with a singular covariance.
- **Documentation:** a join's missing key matches nothing (as in SQL; pandas matches missing keys with each other); SMOTE does not use rows with a missing cell.

## 0.1.0 — 2026-12-25

The first release of SpinoML for Node.js.

- **Data:** loading CSV, TSV and TXT files with No-Code's automatic scan, fixing files No-Code cannot import as they are, profiles, correlations and missing values, cells, and printing in the terminal.
- **Preprocessing:** the 108 operations of No-Code's Script Builder, each as a function and by category, and No-Code's scripts (`DataScript`, `Data.run`), with several datasets at once and splits without leakage.
- **Models:** 26 model classes (24 algorithms and 2 baselines) with training, hyperparameter search, MLP checkpoints (pause, resume, cancel) and predictions, several models compared on the same rows.
- **Charts:** the 52 chart kinds of Visualize Data, saved as SVG, PNG, PDF, CSV, JSON or HTML.
- **Command line:** the `spinoml` command (run, fix, print, profile, train, predict, chart).
- **Files:** every No-Code file format, ZIP downloads included.

It runs the same engine as the website, with browser ↔ Node results checked for exact equality, and makes no network request.
