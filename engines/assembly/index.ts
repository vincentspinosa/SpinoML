/**
 * SpinoML scientific engine entry (AssemblyScript → Wasm).
 * Engine identity: spinoml-wasm-cpu 1.0.0 / AssemblyScript 0.28.21
 *
 * All numerical computation lives here. TypeScript must not provide a
 * numerical fallback (owner priority lock).
 */

export {
  STREAM_SPLIT,
  STREAM_SAMPLE,
  STREAM_MODEL,
  STREAM_FOLD,
  STREAM_SEARCH,
  STREAM_MLP_SHUFFLE,
  STREAM_MLP_DROPOUT,
  STREAM_MLP_INIT,
  STREAM_BOOTSTRAP,
  STREAM_COUNT,
  prngSeed,
  prngIsSeeded,
  prngJump,
  prngSelectStream,
  prngNextU64,
  prngNextF64,
  prngNextBounded,
  fisherYatesShuffleI32,
  prngState0,
  prngState1,
  prngState2,
  prngState3,
  prngSetState,
  prngSnapshotWords,
  prngSaveAll,
  prngLoadAll,
} from "./prng";

export {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
  ERR_NOT_SPD,
  ERR_CONVERGENCE,
  neumaierSum,
  mean,
  variance,
  vecAdd,
  vecSub,
  vecMul,
  vecDiv,
  dot,
  matmul,
  transpose,
  normL1,
  normL2,
  normLinf,
  stableSoftmax,
  quantileType7,
  argsort,
  partitionK,
  pairwiseDistance,
  cholesky,
  svdThin,
} from "./kernels";

export {
  WARN_CONSTANT,
  ERR_ALL_MISSING,
  ERR_ZERO_NORM,
  fitMeanPopStd,
  transformCenterScale,
  fitMinMax,
  transformMinMax,
  fitRobust,
  fitMaxAbs,
  fitDecimalScale,
  fitPareto,
  fitColumnNorm,
  transformDivide,
  transformDivPow10,
  transformRowL2,
  transformRowNorm,
  transformClip,
  transformBinarize,
  fitImputeStat,
  transformImputeConstant,
  transformUnary,
  transformRoundHalfAway,
  transformPower,
  transformAverageRank,
  forwardFill,
  backwardFill,
  linearInterpolate,
} from "./preprocess";

export {
  ERR_UNDEFINED,
  LOG_LOSS_EPS,
  metricMae,
  metricMse,
  metricRmse,
  metricR2,
  metricAdjustedR2,
  metricMape,
  metricSmape,
  metricMedianAe,
  metricMaxError,
  metricMsle,
  metricExplainedVariance,
  metricMaseFromMae,
  metricBinaryConfusion,
  metricAccuracy,
  metricPrecisionFromCounts,
  metricRecallFromCounts,
  metricSpecificityFromCounts,
  metricFBetaFromPR,
  metricMccFromCounts,
  metricCohenKappaFromCounts,
  metricJaccardFromCounts,
  metricBalancedAccuracyFromCounts,
  metricLogLossBinary,
  metricBrier,
  metricRocAucBinary,
  metricAveragePrecisionBinary,
  metricLogLossMulticlass,
  metricMulticlassConfusion,
} from "./metrics";

export {
  CALIB_EQUAL_WIDTH,
  CALIB_QUANTILE,
  metricReliabilityCurve,
  metricReliabilityScratchBytes,
} from "./metrics_calib";

export {
  searchSampleUniform,
  searchSampleLogUniform,
  searchSampleListIndex,
  searchFactoryIterations,
} from "./search";

export {
  metricSilhouette,
  metricCalinskiHarabasz,
  metricDaviesBouldin,
  metricAdjustedRand,
  metricNmiArithmetic,
  metricHomogeneityCompletenessV,
  metricFowlkesMallows,
  metricReconstructionMse,
  metricCumulativeExplainedVariance,
  metricTrustworthiness,
} from "./metrics_unsup";

export { ERR_RANK, linearFitSvd, linearPredict, linearScratchCells } from "./linear";

export { pcaFit, pcaTransform, pcaInverseTransform } from "./pca";

export {
  KNN_WEIGHT_UNIFORM,
  KNN_WEIGHT_DISTANCE,
  KNN_ALG_BRUTE,
  KNN_ALG_KD,
  KNN_ALG_BALL,
  KNN_ALG_AUTO,
  knnBruteQuery,
  knnQuery,
  knnResolveAlgorithm,
  knnTreeNNodes,
  knnTreeScratchBytes,
  knnRegress,
  knnClassify,
} from "./knn";

export { ERR_PRIOR, gnbFit, gnbPredict } from "./gnb";

export {
  KMEANS_INIT_KMEANS_PP,
  KMEANS_INIT_RANDOM,
  KMEANS_INIT_KMEANS_PP,
  KMEANS_INIT_RANDOM,
  KMEANS_INIT_GIVEN,
  KMEANS_ALG_LLOYD,
  kmeansFit,
  kmeansPredict,
} from "./kmeans";

export {
  LINKAGE_WARD,
  LINKAGE_COMPLETE,
  LINKAGE_AVERAGE,
  LINKAGE_SINGLE,
  LINKAGE_WARD,
  LINKAGE_COMPLETE,
  LINKAGE_AVERAGE,
  LINKAGE_SINGLE,
  agglomerativeFit,
  agglomerativeKNeighborsConnectivity,
  agglomerativeSetMetric,
  cophenetCorrelation,
} from "./agglomerative";

export {
  DBSCAN_METRIC_EUCLIDEAN,
  DBSCAN_METRIC_MANHATTAN,
  DBSCAN_METRIC_MINKOWSKI,
  dbscanFit,
} from "./dbscan";

export {
  averagePathLength,
  iforestFit,
  iforestScore,
  iforestSetMaxFeatures,
} from "./iforest";

export {
  CRIT_MSE,
  CRIT_GINI,
  CRIT_ENTROPY,
  CRIT_MAE,
  CRIT_POISSON,
  SPLITTER_BEST,
  SPLITTER_RANDOM,
  MAXFEAT_ALL,
  MAXFEAT_SQRT,
  MAXFEAT_LOG2,
  CART_NODE_STRIDE,
  cartFit,
  cartPredict,
  forestFit,
  cartSetOptions,
  cartPruningPath,
  forestPredictReg,
  forestPredictClf,
} from "./cart";

export {
  LOSS_SQUARED_ERROR,
  LOSS_HUBER,
  LOSS_QUANTILE,
  LOSS_ABSOLUTE_ERROR,
  gbmFitReg,
  gbmPredictReg,
  gbmStagedPredictReg,
  gbmFitClf,
  gbmPredictClf,
  gbmStagedPredictClf,
  gbmSetImportanceBuffer,
  gbmSetOptions,
} from "./gbm";

export {
  COV_FULL,
  COV_TIED,
  COV_DIAG,
  COV_SPHERICAL,
  INIT_KMEANS,
  INIT_RANDOM,
  gmmFit,
  gmmPredict,
} from "./gmm";

export { enetFitCd } from "./enet";

export {
  logisticFitBinaryLbfgs,
  logisticFitMultinomialLbfgs,
  logisticPredictMultinomial,
  logisticPredictBinary,
  logisticPredictOvr,
  lbfgsWorkspaceBytes,
  logisticSetWeights,
  logisticFitProx,
} from "./logistic_lbfgs";

export {
  SVC_LOSS_HINGE,
  SVC_LOSS_SQUARED_HINGE,
  svcFitBinary,
  svcPredictBinary,
  svcFitOvr,
  svcPredictOvr,
  svrFit,
  svrPredict,
} from "./svm";

export {
  KERNEL_LINEAR,
  KERNEL_POLY,
  KERNEL_RBF,
  KERNEL_SIGMOID,
  kernelSvcFitBinary,
  kernelSvcDecision,
  kernelSvcScratchBytes,
  kernelSvrFit,
  kernelSvrPredict,
  kernelSvrScratchBytes,
  svmGammaScale,
} from "./smo";

export {
  newrandSetSeed,
  newrandBounded,
  newrandShuffleI32,
} from "./newrand";

export {
  sigmoidTrain,
  sigmoidPredict,
  multiclassProbability,
} from "./platt";

export {
  MLP_TASK_REGRESSION,
  MLP_TASK_BINARY,
  MLP_TASK_MULTICLASS,
  MLP_ACT_LINEAR,
  MLP_ACT_RELU,
  MLP_ACT_LEAKY_RELU,
  MLP_ACT_SIGMOID,
  MLP_ACT_TANH,
  MLP_ACT_ELU,
  MLP_OPT_SGD,
  MLP_OPT_ADAM,
  MLP_OPT_ADAMW,
  MLP_OPT_RMSPROP,
  MLP_OPT_ADAGRAD,
  MLP_OPT_ADADELTA,
  MLP_LOSS_MSE,
  MLP_LOSS_MAE,
  MLP_LOSS_HUBER,
  MLP_SCHED_NONE,
  MLP_SCHED_STEP,
  MLP_SCHED_EXP,
  MLP_SCHED_PLATEAU,
  mlpParamCount,
  mlpBnAffineCount,
  mlpBnRunningCount,
  mlpTotalParamCount,
  mlpScheduleLr,
  mlpInitWeights,
  mlpFit,
  mlpTrainOneBatch,
  mlpPredict,
  mlpLinearMseGradSample,
  mlpErf,
  mlpActivation,
  mlpSetLayerOptions,
  mlpSetTrainingOptions,
  mlpSetScheduleOptions,
  mlpResetOptions,
  mlpScheduleLrExt,
  mlpPlateauSequence,
  mlpOneCycle,
  mlpLossGrad,
  mlpFitLbfgs,
  mlpOptimizerStep,
  mlpRegressionLossGrad,
  mlpClipGradNorm,
  mlpWeightPenalties,
  mlpBatchNormTrainForward,
  mlpBatchNormEvalForward,
  mlpBatchNormTrainBackward,
} from "./mlp";

export { allocBytes, heapMark, heapReset } from "./memory";

export {
  specialGamma,
  specialLogGamma,
  specialFactorial,
  specialErf,
  exprGamma,
  exprFactorial,
  exprErf,
} from "./special";

export {
  OP_CONST,
  OP_COL,
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_DIV,
  OP_POW,
  OP_NEG,
  exprEval,
  exprReduce,
} from "./expr";

export {
  OUTLIER_Z,
  OUTLIER_MOD_Z,
  OUTLIER_IQR,
  OUTLIER_PERCENTILE,
  ACTION_CAP,
  ACTION_REPLACE,
  ACTION_FLAG,
  ACTION_REMOVE,
  outlierFitZ,
  outlierFitModZ,
  outlierFitIqr,
  outlierFitPercentile,
  outlierDetectZ,
  outlierDetectModZ,
  outlierDetectBounds,
  outlierApply,
} from "./outliers";

export {
  featureColVariance,
  featureVarianceThreshold,
  featurePearson,
  featureCorrFilter,
  featureFRegression,
  featureFClassif,
  featureSelectFromScores,
  featureMutualInfoDiscrete,
  featureRfeStep,
} from "./feature_select";

export {
  fitBoxCoxLambda,
  transformBoxCox,
  fitYeoJohnsonLambda,
  transformYeoJohnson,
  fitQuantileTransform,
  transformQuantile,
  fitBinEdges,
  transformBin,
} from "./transforms";

export {
  featurePolynomialPowers,
  featurePairwiseInteractions,
  featureLag,
  featureDiff,
  featureMonomials,
  featureRolling,
  featureCumulative,
} from "./feature_eng";

export { specialErfinv, specialInvNorm } from "./special";

/** Engine identity string pieces for the host metadata display (D-07). */
export function engineMajor(): i32 {
  return 1;
}
export function engineMinor(): i32 {
  return 0;
}
export function enginePatch(): i32 {
  return 0;
}
export function simdEnabled(): i32 {
  return 0;
}

export {
  BW_SCOTT,
  BW_SILVERMAN,
  densityBandwidth,
  densityGaussianKde,
  densityHistogram,
} from "./density";

export {
  PADJ_BONFERRONI,
  PADJ_BH,
  statGammaP,
  statGammaQ,
  statBetaInc,
  statNormCdf,
  statNormSf,
  statTCdf,
  statTSf,
  statTPpf,
  statFCdf,
  statFSf,
  statChi2Cdf,
  statChi2Sf,
  statChi2Ppf,
  statShapiroWilk,
  statDagostinoK2,
  statAndersonDarling,
  statLilliefors,
  statJarqueBera,
  statDurbinWatson,
  statRegressionScratchCells,
  statBreuschPagan,
  statVif,
  statRankAverage,
  statPearsonTest,
  statSpearmanTest,
  statKendallTauB,
  statCramersV,
  statBootstrapIndices,
  statBootstrapPercentile,
  statBootstrapBca,
  statWilsonInterval,
  statAdjustPValues,
} from "./stats";

export {
  knnImpute,
  lofFit,
  lofScore,
  mahalanobisFit,
  mahalanobisDist,
  smoteGenerate,
  smoteSelectStream,
  cyclicalEncode,
  rowReduce,
  rowPairOp,
  transformRank,
  targetEncodeFit,
  statDigamma,
  mutualInfo,
  chi2Scores,
  describeMoments,
  classBalance,
} from "./prep2";

/** Smoke export: sum two f64s — proves Wasm linkage without a JS math path. */
export function addF64(a: f64, b: f64): f64 {
  return a + b;
}

export { treeImportances, treeImportancesSetNodeWeights, vecExp, informationCriteria } from "./introspect";

export {
  olsInference,
  olsInferenceScratchCells,
  ridgeDiagnostics,
  ridgeDiagnosticsScratchCells,
  centerColumns,
  interceptFromMeans,
  logGrid,
  enetAlphaMax,
  logisticWaldInference,
} from "./linear_inference";

export { isotonicFit, isotonicPredict, calibrationCombine } from "./isotonic";
export { sigmoidTrainTol } from "./platt";
export { forestSetChunk } from "./cart";
export { mlpSetChunk, mlpGetResume, mlpSetResume } from "./mlp";
export {
  metricClassReport,
  metricMccMulticlass,
  metricKappa,
  metricTopK,
  metricThresholdScan,
  metricEce,
  metricTweedieDeviance,
  metricD2Tweedie,
  metricPinball,
  metricD2Pinball,
  metricWape,
  metricIntervalCoverage,
  metricWeightedAverage,
  metricContingency,
  metricAmiFromContingency,
} from "./metrics_ext";
export { cmpMcnemar, cmpPairedT, cmpWilcoxon, cmpDeLong } from "./compare";
export { profileFit, profileMahalanobis, profilePercentile } from "./profile";
export { chartLowess, chartOlsLine, chartMeanCi, chartHist2d, chartKde2d, chartNormalise, chartTakeF64 } from "./chartstats";
export { chartRocCurve, chartPrCurve, chartCalibrationCurve, chartOlsInfluence, chartSilhouetteSamples, chartKDistance, chartMquantile } from "./modelcharts";
