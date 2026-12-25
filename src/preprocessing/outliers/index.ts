/**
 * Outlier detection catalogue (P-26) and Isolation Forest preprocess hook (P-27).
 */

export {
  FACTORY_OUTLIER,
  fitOutlierZ,
  fitOutlierModZ,
  fitOutlierIqr,
  fitOutlierPercentile,
  detectOutliers,
  applyOutlierAction,
  fitDetectApplyOutliers,
  gatherRows,
  type OutlierMethod,
  type OutlierAction,
  type OutlierFitState,
} from "../../engine/outliers-api";

export {
  fitIForestPreprocess,
  transformIForestPreprocess,
  fitDetectIForestOutliers,
  IFOREST_PREPROCESS_EXPLORATION_WARNING,
  type IForestPreprocessFit,
  type IForestPreprocessOptions,
} from "./iforest";
