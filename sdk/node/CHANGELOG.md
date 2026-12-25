# Changelog

Every version of the `spinoml` npm package (SpinoML NodeJS). The versions follow [semantic versioning](https://semver.org), independently of the No-Code website's version.

## 0.1.0 — 2026-12-25

The first release of SpinoML for Node.js.

- **Data:** loading CSV, TSV and TXT files with No-Code's automatic scan, fixing files No-Code cannot import as they are, profiles, correlations and missing values, cells, and printing in the terminal.
- **Preprocessing:** the 108 operations of No-Code's Script Builder, each as a function and by category, and No-Code's scripts (`DataScript`, `Data.run`), with several datasets at once and splits without leakage.
- **Models:** 26 model classes (24 algorithms and 2 baselines) with training, hyperparameter search, MLP checkpoints (pause, resume, cancel) and predictions, several models compared on the same rows.
- **Charts:** the 52 chart kinds of Visualize Data, saved as SVG, PNG, PDF, CSV, JSON or HTML.
- **Command line:** the `spinoml` command (run, fix, print, profile, train, predict, chart).
- **Files:** every No-Code file format, ZIP downloads included.

It runs the same engine as the website, with browser ↔ Node results checked for exact equality, and makes no network request.
