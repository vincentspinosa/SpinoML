/** What the charts drawn by `toEchartsOption` hold. */
export type MetricDirection = "higher_better" | "lower_better";

export interface ChartMetaBase {
  datasetId: string;
  datasetVersion: number;
  datasetFingerprint: string;
  columnNames: string[];
}

export interface HistogramChart extends ChartMetaBase {
  kind: "histogram";
  binEdges: number[];
  counts: number[];
  binCount: number;
  rule: "freedman_diaconis" | "user";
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

/** The metrics of a model, each with its direction. */
export interface MetricBarsChart extends ChartMetaBase {
  kind: "metric_bars";
  metrics: Array<{
    name: string;
    value: number;
    direction: MetricDirection;
    series: string;
  }>;
  /** Each value is the mean over this number of splits. */
  nSplits: number;
  modelLabel: string;
}

/** Correlation matrix (Pearson, Spearman or Kendall). */
export interface CorrelationHeatmapChart extends ChartMetaBase {
  kind: "correlation_heatmap";
  method: "pearson" | "spearman" | "kendall";
  /** Matrix[row][col]; null = undefined (not zero). */
  matrix: Array<Array<number | null>>;
  pairwiseCounts: number[][];
  undefinedReasons: Array<Array<string | null>>;
}

export type BasicChart =
  | HistogramChart
  | MissingBarsChart
  | CategoricalBarsChart
  | HexbinChart
  | MetricBarsChart
  | CorrelationHeatmapChart;
