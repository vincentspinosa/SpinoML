/**
 * SpinoML scientific engine entry (AssemblyScript → Wasm).
 * Engine identity: spinoml-wasm-cpu 1.0.2 / AssemblyScript 0.28.21
 *
 * All numerical computation lives here. TypeScript must not provide a
 * numerical fallback.
 */

export {
  STREAM_SEARCH,
  prngSeed,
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
  ERR_DOMAIN,
  ERR_CONVERGENCE,
  neumaierSum,
  variance,
  vecSub,
  vecDiv,
  quantileType7,
  argsort,
  svdThin,
} from "./kernels";

export {
  WARN_CONSTANT,
  fitMeanPopStd,
  transformCenterScale,
  fitMinMax,
  transformMinMax,
  transformClip,
  fitImputeStat,
  transformUnary,
  transformAverageRank,
  linearInterpolate,
} from "./preprocess";

export {
  ERR_UNDEFINED,
  metricMae,
  metricMse,
  metricRmse,
  metricR2,
  metricMape,
  metricMedianAe,
  metricMaxError,
  metricAccuracy,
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
} from "./search";

export {
  metricSilhouette,
  metricDaviesBouldin,
  metricAdjustedRand,
} from "./metrics_unsup";

export { linearFitSvd, linearPredict, linearScratchCells } from "./linear";


export {
  kmeansFit,
  kmeansPredict,
} from "./kmeans";

export {
  averagePathLength,
  iforestFit,
  iforestScore,
  iforestSetMaxFeatures,
} from "./iforest";

export {
  forestFit,
  cartSetOptions,
  forestPredictReg,
  forestPredictClf,
} from "./cart";

export {
  gbmFitReg,
  gbmPredictReg,
  gbmFitClf,
  gbmPredictClf,
  gbmSetImportanceBuffer,
  gbmSetOptions,
} from "./gbm";

export { enetFitCd } from "./enet";

export {
  logisticFitBinaryLbfgs,
  logisticFitMultinomialLbfgs,
  logisticPredictMultinomial,
  logisticPredictBinary,
  logisticPredictOvr,
  logisticSetWeights,
  logisticSetUnits,
  logisticFitProx,
} from "./logistic_lbfgs";

export {
  sigmoidPredict,
} from "./platt";

export {
  mlpParamCount,
  mlpBnRunningCount,
  mlpTotalParamCount,
  mlpScheduleLr,
  mlpInitWeights,
  mlpFit,
  mlpPredict,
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
} from "./special";

export {
  exprEval,
  exprReduce,
} from "./expr";

export {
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
  fitYeoJohnsonLambda,
  transformYeoJohnson,
  fitBinEdges,
  transformBin,
} from "./transforms";

export {
  featureLag,
  featureDiff,
  featureMonomials,
  featureRolling,
} from "./feature_eng";

export { specialInvNorm } from "./special";

/** Engine identity string pieces for the host metadata display. */
export function engineMajor(): i32 {
  return 1;
}
export function engineMinor(): i32 {
  return 0;
}
export function enginePatch(): i32 {
  return 2;
}
export function simdEnabled(): i32 {
  return 0;
}

export {
  densityHistogram,
} from "./density";

export {
  statGammaP,
  statBetaInc,
  statNormCdf,
  statTCdf,
  statTSf,
  statChi2Cdf,
  statShapiroWilk,
  statJarqueBera,
  statDurbinWatson,
  statRegressionScratchCells,
  statBreuschPagan,
  statPearsonTest,
  statSpearmanTest,
  statKendallTauB,
  statBootstrapIndices,
  statBootstrapPercentile,
  statBootstrapBca,
  statWilsonInterval,
} from "./stats";

export {
  knnImpute,
  smoteGenerate,
  smoteSelectStream,
  cyclicalEncode,
  targetEncodeFit,
  describeMoments,
  classBalance,
} from "./prep2";

/** Smoke export: sum two f64s — proves Wasm linkage without a JS math path. */
export function addF64(a: f64, b: f64): f64 {
  return a + b;
}

export { treeImportances, treeImportancesSetNodeWeights, vecExp, } from "./introspect";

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
export { forestSetChunk, forestSetPruneScratch } from "./cart";
export { mlpSetChunk, mlpGetResume, mlpSetResume } from "./mlp";
export {
  metricClassReport,
  metricMccMulticlass,
  metricThresholdScan,
  metricEce,
  metricWeightedAverage,
  metricContingency,
} from "./metrics_ext";
export { cmpMcnemar, cmpPairedT, cmpWilcoxon, cmpDeLong } from "./compare";
export { profileFit, profileMahalanobis, profilePercentile } from "./profile";
export { chartLowess, chartOlsLine, chartHist2d, } from "./chartstats";
export { chartRocCurve, chartPrCurve, chartCalibrationCurve, chartSilhouetteSamples, chartMquantile } from "./modelcharts";

export { lbfgsWorkspaceBytes } from "./lbfgs";
export { statTPpf, statGammaQ, statNormSf, statFSf, statChi2Sf } from "./stats";
