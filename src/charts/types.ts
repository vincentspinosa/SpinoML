/**
 * Scientific chart input records (P-34 + scope ECDF).
 * Rendered images are not the source of truth (F-42); these values are.
 */

export type ChartKind =
  | "histogram"
  | "boxplot"
  | "missing_bars"
  | "scatter"
  | "categorical_bars"
  | "ecdf"
  | "qq_normal"
  | "violin"
  | "hexbin"
  | "pair_plot"
  | "dendrogram"
  | "residual_vs_feature"
  | "metric_bars"
  | "correlation_heatmap"
  | "profile_table";

export type MetricDirection = "higher_better" | "lower_better";

export interface ChartMetaBase {
  datasetId: string;
  datasetVersion: number;
  datasetFingerprint: string;
  columnNames: string[];
  /** Stage being inspected (P-35). */
  stageLabel: string;
}

export interface HistogramChart extends ChartMetaBase {
  kind: "histogram";
  binEdges: number[];
  counts: number[];
  binCount: number;
  rule: "freedman_diaconis" | "user";
}

export interface BoxPlotChart extends ChartMetaBase {
  kind: "boxplot";
  q1: number;
  q2: number;
  q3: number;
  whiskerLow: number;
  whiskerHigh: number;
  outliers: number[];
  nFinite: number;
}

export interface MissingBarsChart extends ChartMetaBase {
  kind: "missing_bars";
  columns: string[];
  missingCounts: number[];
  rowCount: number;
}

export interface ScatterChart extends ChartMetaBase {
  kind: "scatter";
  x: number[];
  y: number[];
  /** Paired row indices that contributed (both finite). */
  rowIndices: number[];
}

export interface CategoricalBarsChart extends ChartMetaBase {
  kind: "categorical_bars";
  categories: string[];
  counts: number[];
  otherCount: number;
  topN: number;
}

export interface EcdfChart extends ChartMetaBase {
  kind: "ecdf";
  x: number[];
  /** Empirical CDF F̂(x_{(i)}) = i / n (type right-continuous step). */
  f: number[];
  nFinite: number;
}

/** Normal Q-Q: theoretical Φ⁻¹((i−0.5)/n) vs sample order statistics. */
export interface QqNormalChart extends ChartMetaBase {
  kind: "qq_normal";
  theoretical: number[];
  sample: number[];
  nFinite: number;
  /** hazen: (i − 0.5)/n · blom: (i − 0.375)/(n + 0.25), i = 1…n. */
  plottingPosition: "hazen" | "blom";
  /**
   * Reference line through the first and third quartiles (R qqline):
   * slope = (Q3_s − Q1_s)/(Φ⁻¹(0.75) − Φ⁻¹(0.25)), sample = intercept + slope · theoretical.
   * null when fewer than 2 values or IQR = 0.
   */
  referenceLine: { slope: number; intercept: number } | null;
}

/**
 * Violin: Gaussian KDE (Wasm) on a fixed shared grid, bandwidth by rule
 * (Scott 1.06σn^(−1/5) or Silverman 0.9·min(σ, IQR/1.34)·n^(−1/5)), per group
 * by default. Optional one category grouping (one density per group).
 */
export interface ViolinChart extends ChartMetaBase {
  kind: "violin";
  /** Shared evaluation grid (ascending). */
  grid: number[];
  /** dens[g][i] for group g at grid[i] */
  densities: number[][];
  groupLabels: string[];
  /** Bandwidth of the first group (or the common one). */
  bandwidth: number;
  /** Bandwidth used for each group (same order as groupLabels). */
  bandwidths: number[];
  bandwidthRule: "scott" | "silverman";
  bandwidthMode: "per_group" | "common";
  nFinite: number;
  /** Per group [Q1, median, Q3] (type 7), for the inner box of mirrored violins. */
  quartiles?: Array<[number, number, number]>;
}

/** Hexagonal density bins for two numeric columns. */
export interface HexbinChart extends ChartMetaBase {
  kind: "hexbin";
  centersX: number[];
  centersY: number[];
  counts: number[];
  /**
   * Hex radius in normalized units: x and y are rescaled to [0, 1] before
   * binning, so hexagons cover the same share of each axis.
   */
  hexRadius: number;
  nFinite: number;
  gridSize: number;
  /** Data ranges used for the [0, 1] normalisation (hexagon vertices in data units). */
  xRange?: [number, number];
  yRange?: [number, number];
}

/** Pairwise scatters for ≤5 numeric columns (off-diagonal pairs). */
export interface PairPlotChart extends ChartMetaBase {
  kind: "pair_plot";
  /** Selected column names (length 2…5). */
  columns: string[];
  /** Row-major upper-triangle pairs: for i<j, entry at index… */
  pairs: Array<{
    xCol: string;
    yCol: string;
    x: number[];
    y: number[];
  }>;
  nRows: number;
}

/**
 * Agglomerative dendrogram from Wasm return_tree children/distances
 * (sklearn/scipy linkage layout).
 */
export interface DendrogramChart extends ChartMetaBase {
  kind: "dendrogram";
  /** Leaf sample indices in left-to-right order. */
  leafOrder: number[];
  /** Horizontal segments: [x0, y0, x1, y1] in leaf-index / distance space. */
  segments: number[][];
  linkage: string;
  nSamples: number;
  nFeatures: number;
  /** Complete rows available; > nSamples means a seeded random sample was drawn. */
  nCompleteRows: number;
  /** Split-stream seed of the sample (when sampled). */
  sampleSeed: string;
}

/** Residual = truth − prediction vs one feature (MET-15 / MET-16). */
export interface ResidualVsFeatureChart extends ChartMetaBase {
  kind: "residual_vs_feature";
  feature: number[];
  residual: number[];
  rowIndices: number[];
  featureName: string;
  targetName: string;
  /** Model used to form predictions (diagnostic). */
  modelLabel: string;
  nTrain: number;
  nEval: number;
}

/** Metric comparison bars with direction labeled (MET). */
export interface MetricBarsChart extends ChartMetaBase {
  kind: "metric_bars";
  metrics: Array<{
    name: string;
    value: number;
    direction: MetricDirection;
    series: string;
  }>;
  modelLabel: string;
}

/** F-36 correlation heatmap (Pearson factory / Spearman option). */
export interface CorrelationHeatmapChart extends ChartMetaBase {
  kind: "correlation_heatmap";
  method: "pearson" | "spearman" | "kendall";
  /** Matrix[row][col]; null = undefined (not zero). */
  matrix: Array<Array<number | null>>;
  pairwiseCounts: number[][];
  undefinedReasons: Array<Array<string | null>>;
}

/** F-36 profiling summary table (numeric + categorical). */
export interface ProfileTableChart extends ChartMetaBase {
  kind: "profile_table";
  numericRows: Array<{
    column: string;
    count: number;
    missing: number;
    mean: number | null;
    sampleStd: number | null;
    min: number | null;
    q1: number | null;
    q2: number | null;
    q3: number | null;
    max: number | null;
    skewness: number | null;
  }>;
  categoricalRows: Array<{
    column: string;
    count: number;
    missing: number;
    topLevels: string;
  }>;
}

export type InspectionChart =
  | HistogramChart
  | BoxPlotChart
  | MissingBarsChart
  | ScatterChart
  | CategoricalBarsChart
  | EcdfChart
  | QqNormalChart
  | ViolinChart
  | HexbinChart
  | PairPlotChart
  | DendrogramChart
  | ResidualVsFeatureChart
  | MetricBarsChart
  | CorrelationHeatmapChart
  | ProfileTableChart;
