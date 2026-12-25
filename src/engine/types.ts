/** Host-side view of the SpinoML Wasm engine exports. */

export const ENGINE_ID = "spinoml-wasm-cpu 1.0.0 / AssemblyScript 0.28.21";
export const APP_VERSION = "1.0.0";

export const STREAM = {
  split: 0,
  sample: 1,
  model: 2,
  fold: 3,
  search: 4,
  mlp_shuffle: 5,
  mlp_dropout: 6,
  mlp_init: 7,
  bootstrap: 8,
} as const;

export type StreamName = keyof typeof STREAM;

export interface EngineExports {
  memory: WebAssembly.Memory;
  // runtime
  __new?: (size: number, id: number) => number;
  // identity
  engineMajor(): number;
  engineMinor(): number;
  enginePatch(): number;
  simdEnabled(): number;
  addF64(a: number, b: number): number;
  allocBytes(byteLength: number): number;
  heapMark(): number;
  heapReset(mark: number): void;
  // prng
  prngSeed(seed: bigint): void;
  prngIsSeeded(): number;
  prngJump(): void;
  prngSelectStream(streamId: number): number;
  prngNextU64(): number | bigint;
  prngNextF64(): number;
  prngNextBounded(n: number | bigint): number | bigint;
  fisherYatesShuffleI32(ptr: number, n: number): number;
  prngState0(): number | bigint;
  prngState1(): number | bigint;
  prngState2(): number | bigint;
  prngState3(): number | bigint;
  prngSetState(a: bigint, b: bigint, c: bigint, d: bigint): number;
  // kernels
  neumaierSum(ptr: number, n: number, outPtr: number): number;
  mean(ptr: number, n: number, outPtr: number): number;
  variance(ptr: number, n: number, ddof: number, outPtr: number): number;
  vecAdd(a: number, b: number, out: number, n: number): number;
  vecSub(a: number, b: number, out: number, n: number): number;
  vecMul(a: number, b: number, out: number, n: number): number;
  vecDiv(a: number, b: number, out: number, n: number): number;
  dot(a: number, b: number, n: number, outPtr: number): number;
  matmul(
    a: number,
    m: number,
    k: number,
    b: number,
    n: number,
    out: number,
  ): number;
  transpose(a: number, m: number, n: number, out: number): number;
  normL1(ptr: number, n: number, outPtr: number): number;
  normL2(ptr: number, n: number, outPtr: number): number;
  normLinf(ptr: number, n: number, outPtr: number): number;
  stableSoftmax(ptr: number, n: number, out: number): number;
  quantileType7(
    sortedPtr: number,
    n: number,
    p: number,
    outPtr: number,
  ): number;
  argsort(values: number, n: number, indices: number): number;
  partitionK(values: number, n: number, k: number, indices: number): number;
  pairwiseDistance(
    a: number,
    b: number,
    dim: number,
    metric: number,
    p: number,
    outPtr: number,
  ): number;
  cholesky(a: number, n: number, out: number): number;
  svdThin(
    a: number,
    m: number,
    n: number,
    uOut: number,
    sOut: number,
    vtOut: number,
    maxSweeps: number,
  ): number;
  // preprocessing
  fitMeanPopStd(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMean: number,
    outStd: number,
  ): number;
  transformCenterScale(
    values: number,
    valid: number,
    n: number,
    center: number,
    scale: number,
    out: number,
    outValid: number,
  ): number;
  fitMinMax(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMin: number,
    outMax: number,
  ): number;
  transformMinMax(
    values: number,
    valid: number,
    n: number,
    dataMin: number,
    dataMax: number,
    rangeLow: number,
    rangeHigh: number,
    out: number,
    outValid: number,
  ): number;
  fitRobust(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMedian: number,
    outIqr: number,
  ): number;
  fitMaxAbs(
    values: number,
    valid: number,
    n: number,
    outMaxAbs: number,
  ): number;
  fitDecimalScale(
    values: number,
    valid: number,
    n: number,
    outDivisor: number,
  ): number;
  fitPareto(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMean: number,
    outScale: number,
  ): number;
  fitColumnNorm(
    values: number,
    valid: number,
    n: number,
    which: number,
    outNorm: number,
  ): number;
  transformDivPow10(values: number, valid: number, n: number, exp: number, out: number, outValid: number): number;
  transformDivide(
    values: number,
    valid: number,
    n: number,
    divisor: number,
    out: number,
    outValid: number,
  ): number;
  featureMonomials(X: number, valid: number, n: number, k: number, exps: number, nTerms: number, out: number, outValid: number): number;
  featureDiff(values: number, valid: number, n: number, k: number, mode: number, out: number, outValid: number): number;
  transformRowNorm(matrix: number, valid: number, rows: number, cols: number, kind: number, out: number, outValid: number): number;
  transformClip(values: number, valid: number, n: number, lo: number, hi: number, out: number, outValid: number): number;
  transformBinarize(values: number, valid: number, n: number, threshold: number, out: number, outValid: number): number;
  transformRowL2(
    matrix: number,
    valid: number,
    rows: number,
    cols: number,
    out: number,
    outValid: number,
  ): number;
  fitImputeStat(
    values: number,
    valid: number,
    n: number,
    kind: number,
    scratch: number,
    outFill: number,
  ): number;
  transformImputeConstant(
    values: number,
    valid: number,
    n: number,
    fill: number,
    out: number,
    outValid: number,
    indicator: number,
  ): number;
  transformUnary(
    values: number,
    valid: number,
    n: number,
    kind: number,
    shift: number,
    out: number,
    outValid: number,
  ): number;
  transformRoundHalfAway(
    values: number,
    valid: number,
    n: number,
    decimals: number,
    out: number,
    outValid: number,
  ): number;
  forwardFill(
    values: number,
    valid: number,
    n: number,
    limit: number,
    out: number,
    outValid: number,
  ): number;
  backwardFill(
    values: number,
    valid: number,
    n: number,
    limit: number,
    out: number,
    outValid: number,
  ): number;
  linearInterpolate(
    values: number,
    valid: number,
    n: number,
    out: number,
    outValid: number,
    xs: number,
    hasX: number,
  ): number;
  transformPower(
    values: number,
    valid: number,
    n: number,
    exponent: number,
    shift: number,
    out: number,
    outValid: number,
  ): number;
  transformAverageRank(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    out: number,
    outValid: number,
  ): number;
  // metrics
  metricMae(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricMse(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricRmse(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricR2(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricAdjustedR2(
    r2: number,
    n: number,
    nFeaturesExclIntercept: number,
    outValue: number,
  ): number;
  metricMape(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricSmape(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricMedianAe(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricMaxError(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricMsle(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricExplainedVariance(
    y: number,
    p: number,
    validY: number,
    validP: number,
    n: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricMaseFromMae(mae: number, scale: number, outValue: number): number;
  metricBinaryConfusion(y: number, pred: number, n: number, out4: number): number;
  metricAccuracy(y: number, pred: number, n: number, outValue: number): number;
  metricPrecisionFromCounts(
    tp: number,
    fp: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricRecallFromCounts(
    tp: number,
    fn: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricSpecificityFromCounts(
    tn: number,
    fp: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricFBetaFromPR(
    precision: number,
    recall: number,
    beta: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricMccFromCounts(
    tn: number,
    fp: number,
    fn: number,
    tp: number,
    outValue: number,
  ): number;
  metricCohenKappaFromCounts(
    tn: number,
    fp: number,
    fn: number,
    tp: number,
    outValue: number,
  ): number;
  metricJaccardFromCounts(
    tp: number,
    fp: number,
    fn: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricBalancedAccuracyFromCounts(
    tn: number,
    fp: number,
    fn: number,
    tp: number,
    zeroDivisionMode: number,
    outValue: number,
  ): number;
  metricLogLossBinary(y: number, probs: number, n: number, outValue: number): number;
  metricBrier(y: number, probs: number, n: number, outValue: number): number;
  metricRocAucBinary(
    y: number,
    scores: number,
    n: number,
    scratch: number,
    outValue: number,
  ): number;
  metricAveragePrecisionBinary(
    y: number,
    scores: number,
    n: number,
    scratch: number,
    outValue: number,
  ): number;
  metricLogLossMulticlass(
    yClassIds: number,
    probs: number,
    n: number,
    nClasses: number,
    outValue: number,
  ): number;
  metricMulticlassConfusion(
    y: number,
    pred: number,
    n: number,
    nClasses: number,
    out: number,
  ): number;
  // MET-09 calibration
  metricReliabilityCurve(
    y: number,
    probs: number,
    n: number,
    nBins: number,
    strategy: number,
    scratch: number,
    outMeanPred: number,
    outFracPos: number,
    outCount: number,
    outEmptyCount: number,
    outNonEmptyCount: number,
  ): number;
  metricReliabilityScratchBytes(n: number, nBins: number): number;
  // F-48 search sampling (STREAM_SEARCH)
  searchSampleUniform(low: number, high: number, outValue: number): number;
  searchSampleLogUniform(low: number, high: number, outValue: number): number;
  searchSampleListIndex(n: number, outIndex: number): number;
  searchFactoryIterations(): number;
  // MET-06 / MET-07 unsupervised metrics
  metricSilhouette(
    X: number,
    labels: number,
    n: number,
    nFeat: number,
    noiseLabel: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricCalinskiHarabasz(
    X: number,
    labels: number,
    n: number,
    nFeat: number,
    noiseLabel: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricDaviesBouldin(
    X: number,
    labels: number,
    n: number,
    nFeat: number,
    noiseLabel: number,
    scratch: number,
    outValue: number,
    outExcluded: number,
  ): number;
  metricAdjustedRand(
    labelsTrue: number,
    labelsPred: number,
    n: number,
    scratch: number,
    outValue: number,
  ): number;
  metricNmiArithmetic(
    labelsTrue: number,
    labelsPred: number,
    n: number,
    scratch: number,
    outValue: number,
  ): number;
  metricHomogeneityCompletenessV(
    labelsTrue: number,
    labelsPred: number,
    n: number,
    mode: number,
    scratch: number,
    outValue: number,
  ): number;
  metricFowlkesMallows(
    labelsTrue: number,
    labelsPred: number,
    n: number,
    scratch: number,
    outValue: number,
  ): number;
  metricReconstructionMse(
    original: number,
    reconstructed: number,
    n: number,
    nFeat: number,
    outValue: number,
  ): number;
  metricCumulativeExplainedVariance(
    ratios: number,
    k: number,
    outCum: number,
  ): number;
  metricTrustworthiness(
    X: number,
    Y: number,
    n: number,
    nFeat: number,
    nEmb: number,
    nNeighbors: number,
    scratch: number,
    outValue: number,
  ): number;
  // linear models
  linearFitSvd(
    X: number,
    y: number,
    m: number,
    n: number,
    sampleWeights: number,
    fitIntercept: number,
    alpha: number,
    tol: number,
    scratch: number,
    outCoef: number,
    outIntercept: number,
    outRank: number,
  ): number;
  linearPredict(
    X: number,
    coef: number,
    intercept: number,
    m: number,
    n: number,
    out: number,
  ): number;
  // PCA
  pcaFit(
    X: number,
    m: number,
    n: number,
    nComponentsMode: number,
    nComponentsInt: number,
    varianceFrac: number,
    scratch: number,
    outMean: number,
    outComponents: number,
    outExplainedVar: number,
    outExplainedVarRatio: number,
    outSingular: number,
    outNComponents: number,
    outNoiseVariance: number,
  ): number;
  pcaTransform(
    X: number,
    mean: number,
    components: number,
    m: number,
    n: number,
    k: number,
    whiten: number,
    explainedVar: number,
    out: number,
  ): number;
  pcaInverseTransform(
    scores: number,
    mean: number,
    components: number,
    m: number,
    n: number,
    k: number,
    whiten: number,
    explainedVar: number,
    out: number,
  ): number;
  // KNN
  knnBruteQuery(
    Xtrain: number,
    nTrain: number,
    nFeat: number,
    query: number,
    k: number,
    metric: number,
    p: number,
    scratch: number,
    outIdx: number,
    outDist: number,
  ): number;
  knnQuery(
    Xtrain: number,
    nTrain: number,
    nFeat: number,
    query: number,
    k: number,
    metric: number,
    p: number,
    algorithm: number,
    leafSize: number,
    scratch: number,
    outIdx: number,
    outDist: number,
  ): number;
  knnResolveAlgorithm(
    algorithm: number,
    nTrain: number,
    nFeat: number,
    k: number,
    metric: number,
    p: number,
  ): number;
  knnTreeNNodes(nSamples: number, leafSize: number): number;
  knnTreeScratchBytes(
    nTrain: number,
    nFeat: number,
    k: number,
    leafSize: number,
    treeKind: number,
  ): number;
  knnRegress(
    Xtrain: number,
    yTrain: number,
    nTrain: number,
    nFeat: number,
    Xquery: number,
    mQuery: number,
    k: number,
    weightMode: number,
    metric: number,
    p: number,
    algorithm: number,
    leafSize: number,
    scratch: number,
    outY: number,
  ): number;
  knnClassify(
    Xtrain: number,
    yTrain: number,
    nTrain: number,
    nFeat: number,
    Xquery: number,
    mQuery: number,
    k: number,
    nClasses: number,
    weightMode: number,
    metric: number,
    p: number,
    algorithm: number,
    leafSize: number,
    scratch: number,
    outPred: number,
    outProbs: number,
    outTie: number,
  ): number;
  // Gaussian NB
  gnbFit(
    X: number,
    y: number,
    m: number,
    nFeat: number,
    nClasses: number,
    sampleWeights: number,
    userPriors: number,
    varSmoothing: number,
    outTheta: number,
    outVar: number,
    outClassCount: number,
    outPriors: number,
  ): number;
  gnbPredict(
    X: number,
    m: number,
    nFeat: number,
    nClasses: number,
    theta: number,
    variance: number,
    priors: number,
    scratch: number,
    outPred: number,
    outProbs: number,
  ): number;
  kmeansFit(
    X: number,
    m: number,
    n: number,
    k: number,
    initMethod: number,
    nInit: number,
    maxIter: number,
    tol: number,
    algorithm: number,
    scratch: number,
    outCenters: number,
    outLabels: number,
    outInertia: number,
    outNIter: number,
  ): number;
  kmeansPredict(
    X: number,
    m: number,
    n: number,
    k: number,
    centers: number,
    outLabels: number,
  ): number;
  agglomerativeKNeighborsConnectivity(
    X: number,
    n: number,
    nFeat: number,
    nNeighbors: number,
    conn: number,
    distScratch: number,
    idxScratch: number,
  ): number;
  agglomerativeFit(
    X: number,
    n: number,
    nFeat: number,
    nClusters: number,
    linkage: number,
    useThreshold: number,
    distanceThreshold: number,
    useConnectivity: number,
    connectivity: number,
    compScratch: number,
    stackScratch: number,
    moments: number,
    dist: number,
    size: number,
    parent: number,
    active: number,
    outLabels: number,
    outChildren: number,
    outDistances: number,
  ): number;
  dbscanFit(
    X: number,
    n: number,
    nFeat: number,
    eps: number,
    minSamples: number,
    metric: number,
    p: number,
    neigh: number,
    counts: number,
    isCore: number,
    stack: number,
    distTmp: number,
    outLabels: number,
    outCoreSampleMask: number,
  ): number;
  averagePathLength(n: number): number;
  iforestFit(
    X: number,
    n: number,
    nFeat: number,
    nEstimators: number,
    maxSamplesArg: number,
    contamination: number,
    bootstrap: number,
    sampleBuf: number,
    nodes: number,
    maxNodes: number,
    treeRoots: number,
    tmpRoot: number,
    outScores: number,
    outOffset: number,
    outMaxSamples: number,
    outNodeCount: number,
  ): number;
  iforestScore(
    X: number,
    m: number,
    nFeat: number,
    nEstimators: number,
    maxSamples: number,
    offset: number,
    nodes: number,
    treeRoots: number,
    outScores: number,
    outDecision: number,
    outPred: number,
  ): number;
  cartFit(
    X: number,
    y: number,
    n: number,
    nFeat: number,
    criterion: number,
    nClasses: number,
    maxDepth: number,
    minSamplesSplit: number,
    minSamplesLeaf: number,
    minImpurityDecrease: number,
    maxFeatMode: number,
    bootstrap: number,
    splitter: number,
    ccpAlpha: number,
    sampleIdx: number,
    nodes: number,
    maxNodes: number,
    classProbs: number,
    impurities: number,
    featScratch: number,
    wCounts: number,
    leftIdx: number,
    rightIdx: number,
    yScratch: number,
    sampleWeights: number,
    outRoot: number,
    outNodeCount: number,
  ): number;
  cartPredict(
    X: number,
    m: number,
    nFeat: number,
    nodes: number,
    root: number,
    outPred: number,
  ): number;
  forestFit(
    X: number,
    y: number,
    n: number,
    nFeat: number,
    nEstimators: number,
    criterion: number,
    nClasses: number,
    maxDepth: number,
    minSamplesSplit: number,
    minSamplesLeaf: number,
    minImpurityDecrease: number,
    maxFeatMode: number,
    bootstrap: number,
    splitter: number,
    ccpAlpha: number,
    oobFlag: number,
    sampleIdx: number,
    nodes: number,
    maxNodes: number,
    classProbs: number,
    impurities: number,
    featScratch: number,
    wCounts: number,
    leftIdx: number,
    rightIdx: number,
    yScratch: number,
    sampleWeights: number,
    treeRoots: number,
    tmpRoot: number,
    oobSeen: number,
    oobCount: number,
    oobSum: number,
    oobPred: number,
    outOobScore: number,
    outNodeCount: number,
  ): number;
  forestPredictReg(
    X: number,
    m: number,
    nFeat: number,
    nEstimators: number,
    nodes: number,
    treeRoots: number,
    outPred: number,
  ): number;
  forestPredictClf(
    X: number,
    m: number,
    nFeat: number,
    nEstimators: number,
    nClasses: number,
    nodes: number,
    treeRoots: number,
    classProbs: number,
    scratch: number,
    outPred: number,
    outProba: number,
  ): number;
  gbmFitReg(
    X: number,
    y: number,
    n: number,
    nFeat: number,
    nEstimators: number,
    learningRate: number,
    maxDepth: number,
    minSamplesSplit: number,
    minSamplesLeaf: number,
    subsample: number,
    loss: number,
    alpha: number,
    startStage: number,
    nodeCursor: number,
    F: number,
    residual: number,
    work: number,
    sampleIdx: number,
    sortBuf: number,
    nodes: number,
    maxNodes: number,
    treeRoots: number,
    tmpRoot: number,
    stagedOut: number,
    outInit: number,
    outNodeCount: number,
  ): number;
  gbmPredictReg(
    X: number,
    m: number,
    nFeat: number,
    nEstimators: number,
    learningRate: number,
    init: number,
    nodes: number,
    treeRoots: number,
    outPred: number,
  ): number;
  gbmStagedPredictReg(
    X: number,
    m: number,
    nFeat: number,
    nEstimators: number,
    learningRate: number,
    init: number,
    nodes: number,
    treeRoots: number,
    outStaged: number,
  ): number;
  gbmFitClf(
    X: number,
    y: number,
    n: number,
    nFeat: number,
    nClasses: number,
    nEstimators: number,
    learningRate: number,
    maxDepth: number,
    minSamplesSplit: number,
    minSamplesLeaf: number,
    subsample: number,
    startStage: number,
    nodeCursor: number,
    F: number,
    residual: number,
    hess: number,
    probs: number,
    sampleIdx: number,
    sortBuf: number,
    nodes: number,
    maxNodes: number,
    treeRoots: number,
    tmpRoot: number,
    stagedPred: number,
    outInit: number,
    outNodeCount: number,
  ): number;
  gbmPredictClf(
    X: number,
    m: number,
    nFeat: number,
    nClasses: number,
    nEstimators: number,
    learningRate: number,
    init: number,
    nodes: number,
    treeRoots: number,
    scratch: number,
    outPred: number,
    outProba: number,
  ): number;
  gbmStagedPredictClf(
    X: number,
    m: number,
    nFeat: number,
    nClasses: number,
    nEstimators: number,
    learningRate: number,
    init: number,
    nodes: number,
    treeRoots: number,
    scratch: number,
    outStaged: number,
  ): number;
  gmmFit(
    X: number,
    n: number,
    d: number,
    k: number,
    covType: number,
    tol: number,
    regCovar: number,
    maxIter: number,
    nInit: number,
    initMethod: number,
    resp: number,
    weights: number,
    means: number,
    cov: number,
    chol: number,
    nk: number,
    scratch: number,
    kmScratch: number,
    bestBuf: number,
    outLl: number,
    outNIter: number,
    outConverged: number,
  ): number;
  gmmPredict(
    X: number,
    n: number,
    d: number,
    k: number,
    covType: number,
    weights: number,
    means: number,
    cov: number,
    chol: number,
    scratch: number,
    logProb: number,
    outLabels: number,
    outProba: number,
  ): number;
  enetFitCd(
    X: number,
    y: number,
    m: number,
    n: number,
    alpha: number,
    l1Ratio: number,
    tol: number,
    maxIter: number,
    selection: number,
    positive: number,
    coef: number,
    residual: number,
    normCols: number,
    xtA: number,
    outGap: number,
    outNIter: number,
    outTolUsed: number,
  ): number;
  logisticPredictBinary(
    X: number,
    m: number,
    n: number,
    coef: number,
    intercept: number,
    outPred: number,
    outProba: number,
  ): number;
  logisticPredictOvr(
    X: number,
    m: number,
    n: number,
    nClasses: number,
    coef: number,
    intercepts: number,
    outPred: number,
    outProba: number,
  ): number;
  logisticFitBinaryLbfgs(
    X: number,
    y: number,
    m: number,
    n: number,
    C: number,
    fitIntercept: number,
    tol: number,
    maxIter: number,
    coef: number,
    outIntercept: number,
    scratch: number,
    outNIter: number,
  ): number;
  logisticFitMultinomialLbfgs(
    X: number,
    y: number,
    m: number,
    n: number,
    K: number,
    C: number,
    fitIntercept: number,
    tol: number,
    maxIter: number,
    coefOut: number,
    intercepts: number,
    scratch: number,
    outNIter: number,
  ): number;
  logisticPredictMultinomial(
    X: number,
    m: number,
    n: number,
    K: number,
    coef: number,
    intercepts: number,
    outPred: number,
    outProba: number,
  ): number;
  lbfgsWorkspaceBytes(n: number): number;
  svcFitBinary(
    X: number,
    y: number,
    m: number,
    n: number,
    C: number,
    loss: number,
    fitIntercept: number,
    tol: number,
    maxIter: number,
    coef: number,
    outIntercept: number,
    scratch: number,
    outNIter: number,
  ): number;
  svcPredictBinary(
    X: number,
    m: number,
    n: number,
    coef: number,
    intercept: number,
    outPred: number,
    outScore: number,
  ): number;
  svcFitOvr(
    X: number,
    y: number,
    m: number,
    n: number,
    nClasses: number,
    C: number,
    loss: number,
    fitIntercept: number,
    tol: number,
    maxIter: number,
    coefOut: number,
    intercepts: number,
    scratch: number,
    outNIter: number,
  ): number;
  svcPredictOvr(
    X: number,
    m: number,
    n: number,
    nClasses: number,
    coef: number,
    intercepts: number,
    outPred: number,
    outScore: number,
  ): number;
  svrFit(
    X: number,
    y: number,
    m: number,
    n: number,
    C: number,
    epsilon: number,
    fitIntercept: number,
    tol: number,
    maxIter: number,
    coef: number,
    outIntercept: number,
    scratch: number,
    outNIter: number,
  ): number;
  svrPredict(
    X: number,
    m: number,
    n: number,
    coef: number,
    intercept: number,
    outPred: number,
  ): number;
  KERNEL_LINEAR: number;
  KERNEL_POLY: number;
  KERNEL_RBF: number;
  KERNEL_SIGMOID: number;
  kernelSvcFitBinary(
    X: number,
    yLabels: number,
    m: number,
    n: number,
    kernelType: number,
    gamma: number,
    degree: number,
    coef0: number,
    Cp: number,
    Cn: number,
    sampleWeights: number,
    eps: number,
    shrinking: number,
    maxIter: number,
    outDual: number,
    outRho: number,
    outNIter: number,
    outLab0: number,
    outLab1: number,
    scratch: number,
  ): number;
  kernelSvcDecision(
    Xquery: number,
    nQuery: number,
    Xtrain: number,
    dual: number,
    m: number,
    n: number,
    kernelType: number,
    gamma: number,
    degree: number,
    coef0: number,
    rho: number,
    outScores: number,
  ): number;
  kernelSvcScratchBytes(m: number, n: number): number;
  kernelSvrFit(
    X: number,
    yTargets: number,
    m: number,
    n: number,
    kernelType: number,
    gamma: number,
    degree: number,
    coef0: number,
    C: number,
    epsilon: number,
    eps: number,
    shrinking: number,
    maxIter: number,
    outDual: number,
    outRho: number,
    outNIter: number,
    scratch: number,
  ): number;
  kernelSvrPredict(
    Xquery: number,
    nQuery: number,
    Xtrain: number,
    dual: number,
    m: number,
    n: number,
    kernelType: number,
    gamma: number,
    degree: number,
    coef0: number,
    rho: number,
    outPred: number,
  ): number;
  kernelSvrScratchBytes(m: number, n: number): number;
  newrandSetSeed(seed: number): void;
  newrandBounded(range: number): number;
  newrandShuffleI32(ptr: number, n: number): number;
  sigmoidTrain(
    decValues: number,
    labels: number,
    l: number,
    outA: number,
    outB: number,
    tScratch: number,
  ): number;
  sigmoidPredict(decisionValue: number, A: number, B: number): number;
  sigmoidTrainTol(decValues: number, labels: number, l: number, outA: number, outB: number, tScratch: number, eps: number, maxIter: number): number;
  isotonicFit(x: number, y: number, w: number, n: number, scratch: number, outX: number, outY: number, outW: number, outM: number): number;
  isotonicPredict(tx: number, ty: number, m: number, x: number, n: number, out: number): number;
  calibrationCombine(cal: number, nMembers: number, n: number, k: number, kc: number, out: number): number;
  multiclassProbability(
    k: number,
    r: number,
    p: number,
    Qscratch: number,
    QpScratch: number,
  ): number;
  mlpParamCount(widths: number, nLayers: number): number;
  mlpBnAffineCount(widths: number, nLayers: number): number;
  mlpBnRunningCount(widths: number, nLayers: number): number;
  mlpTotalParamCount(widths: number, nLayers: number, useBn: number): number;
  mlpScheduleLr(
    baseLr: number,
    scheduleKind: number,
    epoch: number,
    stepSize: number,
    gamma: number,
  ): number;
  mlpInitWeights(widths: number, nLayers: number, params: number): number;
  mlpFit(
    X: number,
    y: number,
    m: number,
    widths: number,
    nLayers: number,
    hiddenAct: number,
    task: number,
    leakySlope: number,
    eluAlpha: number,
    opt: number,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    momentum: number,
    dampening: number,
    nesterov: number,
    batchSize: number,
    epochs: number,
    shuffle: number,
    params: number,
    grad: number,
    mBuf: number,
    vBuf: number,
    scratch: number,
    outHistory: number,
    outFinalLoss: number,
    dropoutP: number,
    earlyStopping: number,
    patience: number,
    minImprovement: number,
    Xval: number,
    yval: number,
    mVal: number,
    bestParams: number,
    skipInit: number,
    inAdamT: number,
    startEpoch: number,
    outAdamT: number,
    outStoppedEpoch: number,
    lossKind: number,
    huberDelta: number,
    l1Penalty: number,
    l2Penalty: number,
    gradClip: number,
    gradClipMax: number,
    useBn: number,
    bnMomentum: number,
    bnEps: number,
    bnRunning: number,
    scheduleKind: number,
    scheduleStep: number,
    scheduleGamma: number,
    schedulePatience: number,
    outBnSkipped: number,
    sBuf: number,
    amsgrad: number,
    rmsCentered: number,
  ): number;
  mlpTrainOneBatch(
    X: number,
    y: number,
    nIn: number,
    widths: number,
    nLayers: number,
    hiddenAct: number,
    task: number,
    leakySlope: number,
    eluAlpha: number,
    opt: number,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    momentum: number,
    dampening: number,
    nesterov: number,
    params: number,
    grad: number,
    mBuf: number,
    vBuf: number,
    indices: number,
    start: number,
    end: number,
    dropoutP: number,
    scratch: number,
    adamTIn: number,
    outAdamT: number,
    outBatchLoss: number,
    lossKind: number,
    huberDelta: number,
    l1Penalty: number,
    l2Penalty: number,
    gradClip: number,
    gradClipMax: number,
    sBuf: number,
    amsgrad: number,
    rmsCentered: number,
  ): number;
  mlpOptimizerStep(
    opt: number,
    params: number,
    grad: number,
    mBuf: number,
    vBuf: number,
    nParams: number,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    momentum: number,
    dampening: number,
    nesterov: number,
    adamTIn: number,
    outAdamT: number,
    sBuf: number,
    amsgrad: number,
    rmsCentered: number,
  ): number;
  mlpPredict(
    X: number,
    m: number,
    widths: number,
    nLayers: number,
    params: number,
    hiddenAct: number,
    task: number,
    leakySlope: number,
    eluAlpha: number,
    threshold: number,
    scratch: number,
    outPred: number,
    outProba: number,
    useBn: number,
    bnEps: number,
    bnRunning: number,
  ): number;
  metricClassReport(conf: number, k: number, beta: number, zeroDivision: number, out: number): number;
  metricMccMulticlass(conf: number, k: number, out: number): number;
  metricKappa(conf: number, k: number, weighting: number, out: number): number;
  metricTopK(y: number, proba: number, n: number, k: number, topK: number, out: number): number;
  metricThresholdScan(y: number, score: number, n: number, scratch: number, out: number): number;
  metricEce(correct: number, conf: number, n: number, nBins: number, scratch: number, out: number): number;
  metricTweedieDeviance(y: number, p: number, n: number, power: number, out: number): number;
  metricD2Tweedie(y: number, p: number, n: number, power: number, scratch: number, out: number): number;
  metricPinball(y: number, p: number, n: number, alpha: number, out: number): number;
  metricD2Pinball(y: number, p: number, n: number, alpha: number, scratch: number, out: number): number;
  metricWape(y: number, p: number, n: number, out: number): number;
  metricIntervalCoverage(y: number, lo: number, hi: number, n: number, out: number): number;
  metricWeightedAverage(v: number, w: number, n: number, out: number): number;
  metricContingency(a: number, b: number, n: number, ka: number, kb: number, out: number): number;
  metricAmiFromContingency(cont: number, ka: number, kb: number, scratch: number, out: number): number;
  cmpMcnemar(b: number, c: number, exact: number, out: number): number;
  cmpPairedT(d: number, n: number, testTrainRatio: number, scratch: number, out: number): number;
  cmpWilcoxon(d: number, n: number, scratch: number, out: number): number;
  cmpDeLong(y: number, s1: number, s2: number, n: number, scratch: number, out: number): number;
  profileFit(X: number, n: number, p: number, outMin: number, outMax: number, outMean: number, outL: number, outD2: number, scratch: number, outRidge: number): number;
  profileMahalanobis(X: number, m: number, p: number, mean: number, L: number, scratch: number, out: number): number;
  profilePercentile(sortedRef: number, r: number, values: number, m: number, out: number): number;
  chartRocCurve(y: number, score: number, n: number, scratch: number, outFpr: number, outTpr: number, outThr: number, info: number): number;
  chartPrCurve(y: number, score: number, n: number, scratch: number, outP: number, outR: number, outThr: number, outF1: number, info: number): number;
  chartCalibrationCurve(y: number, prob: number, n: number, nBins: number, strategy: number, scratch: number, outPred: number, outTrue: number, outCount: number, outEdges: number, info: number): number;
  chartOlsInfluence(X: number, y: number, n: number, p: number, intercept: number, scratch: number, out: number, info: number): number;
  chartSilhouetteSamples(X: number, labels: number, n: number, p: number, k: number, scratch: number, out: number): number;
  chartKDistance(X: number, n: number, p: number, k: number, scratch: number, out: number): number;
  chartMquantile(sorted: number, n: number, p: number, alphap: number, betap: number): number;
  chartLowess(x: number, y: number, n: number, frac: number, it: number, scratch: number, out: number): number;
  chartOlsLine(x: number, y: number, n: number, out: number): number;
  chartMeanCi(v: number, n: number, level: number, out: number): number;
  chartHist2d(x: number, y: number, n: number, nx: number, ny: number, x0: number, x1: number, y0: number, y1: number, out: number): number;
  chartKde2d(x: number, y: number, n: number, gx: number, ngx: number, gy: number, ngy: number, hx: number, hy: number, out: number): number;
  chartNormalise(v: number, n: number, lo: number, hi: number, out: number): number;
  chartTakeF64(src: number, idx: number, m: number, out: number): number;
  mlpErf(x: number): number;
  mlpActivation(kind: number, x: number, leakySlope: number, eluAlpha: number, outValue: number, outGrad: number): number;
  mlpSetLayerOptions(acts: number, drops: number, nHidden: number, alphaDropout: number): number;
  mlpSetTrainingOptions(initKind: number, classWeights: number, nClassWeights: number, labelSmoothing: number, focal: number, focalGamma: number, quantile: number, nadamMomentumDecay: number): number;
  mlpSetScheduleOptions(warmupEpochs: number, warmupStartFactor: number, tMult: number, ocPctStart: number, ocDivFactor: number, ocFinalDivFactor: number, ocCycleMomentum: number, ocBaseMomentum: number, ocMaxMomentum: number): number;
  mlpResetOptions(): void;
  mlpSetChunk(endEpoch: number): number;
  /** Chunked-fit loop state as 8 f64 (pause/resume). */
  mlpGetResume(out: number): void;
  mlpSetResume(inp: number): void;
  /** Whole PRNG (every named stream) as u64 words: pause/resume. */
  prngSnapshotWords(): number;
  prngSaveAll(out: number): void;
  prngLoadAll(inp: number): number;
  forestSetChunk(start: number, end: number, cursor: number): number;
  mlpScheduleLrExt(baseLr: number, scheduleKind: number, epoch: number, stepSize: number, gamma: number): number;
  mlpPlateauSequence(monitors: number, n: number, lr0: number, factor: number, patience: number, outLr: number): number;
  mlpOneCycle(step: number, total: number, maxLr: number, outLr: number, outMom: number): number;
  mlpLossGrad(X: number, y: number, m: number, widths: number, nLayers: number, hiddenAct: number, task: number, leakySlope: number, eluAlpha: number, params: number, grad: number, scratch: number, lossKind: number, huberDelta: number, l1Penalty: number, l2Penalty: number): number;
  mlpFitLbfgs(X: number, y: number, m: number, widths: number, nLayers: number, hiddenAct: number, task: number, leakySlope: number, eluAlpha: number, params: number, grad: number, scratch: number, work: number, outHistory: number, outFinalLoss: number, outNIter: number, maxIter: number, historySize: number, lr: number, tolGrad: number, tolChange: number, lineSearch: number, lossKind: number, huberDelta: number, l1Penalty: number, l2Penalty: number, skipInit: number): number;
  mlpLinearMseGradSample(
    x: number,
    y: number,
    w: number,
    b: number,
    outLoss: number,
    outGw: number,
    outGb: number,
  ): number;
  mlpRegressionLossGrad(
    pred: number,
    target: number,
    lossKind: number,
    huberDelta: number,
    outLoss: number,
    outDPred: number,
  ): number;
  mlpClipGradNorm(grad: number, nParams: number, maxNorm: number): number;
  mlpWeightPenalties(
    params: number,
    grad: number,
    widths: number,
    nLayers: number,
    l1: number,
    l2: number,
    addGrad: number,
    outPen: number,
  ): number;
  mlpBatchNormTrainForward(
    x: number,
    N: number,
    C: number,
    gamma: number,
    beta: number,
    runningMean: number,
    runningVar: number,
    momentum: number,
    eps: number,
    out: number,
    xhat: number,
    meanOut: number,
    invStdOut: number,
  ): number;
  mlpBatchNormEvalForward(
    x: number,
    N: number,
    C: number,
    gamma: number,
    beta: number,
    runningMean: number,
    runningVar: number,
    eps: number,
    out: number,
  ): number;
  mlpBatchNormTrainBackward(
    dout: number,
    xhat: number,
    mean: number,
    invStd: number,
    gamma: number,
    N: number,
    C: number,
    dx: number,
    dgamma: number,
    dbeta: number,
  ): number;
  // special / expressions (P-15 / P-16)
  specialGamma(x: number): number;
  specialLogGamma(x: number): number;
  specialFactorial(x: number): number;
  specialErf(x: number): number;
  exprGamma(
    values: number,
    valid: number,
    n: number,
    out: number,
    outValid: number,
  ): number;
  exprFactorial(
    values: number,
    valid: number,
    n: number,
    out: number,
    outValid: number,
  ): number;
  exprErf(
    values: number,
    valid: number,
    n: number,
    out: number,
    outValid: number,
  ): number;
  exprEval(
    ops: number,
    nOps: number,
    consts: number,
    cols: number,
    colValid: number,
    nRows: number,
    nCols: number,
    out: number,
    outValid: number,
    scratch: number,
  ): number;
  exprReduce(
    values: number,
    valid: number,
    n: number,
    kind: number,
    outPtr: number,
  ): number;
  // outliers (P-26)
  outlierFitZ(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMean: number,
    outStd: number,
  ): number;
  outlierFitModZ(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    outMedian: number,
    outMad: number,
  ): number;
  outlierFitIqr(
    values: number,
    valid: number,
    n: number,
    mult: number,
    scratch: number,
    outLo: number,
    outHi: number,
  ): number;
  outlierFitPercentile(
    values: number,
    valid: number,
    n: number,
    pLo: number,
    pHi: number,
    scratch: number,
    outLo: number,
    outHi: number,
  ): number;
  outlierDetectZ(
    values: number,
    valid: number,
    n: number,
    mean: number,
    std: number,
    threshold: number,
    outFlags: number,
  ): number;
  outlierDetectModZ(
    values: number,
    valid: number,
    n: number,
    median: number,
    mad: number,
    threshold: number,
    outFlags: number,
  ): number;
  outlierDetectBounds(
    values: number,
    valid: number,
    n: number,
    lo: number,
    hi: number,
    outFlags: number,
  ): number;
  outlierApply(
    values: number,
    valid: number,
    n: number,
    flags: number,
    action: number,
    lo: number,
    hi: number,
    replaceConst: number,
    outValues: number,
    outValid: number,
  ): number;
  // feature selection (P-30)
  featureColVariance(
    values: number,
    valid: number,
    n: number,
    outVar: number,
  ): number;
  featureVarianceThreshold(
    X: number,
    valid: number,
    nRows: number,
    nCols: number,
    threshold: number,
    colScratch: number,
    validScratch: number,
    outVar: number,
    outKeep: number,
  ): number;
  featurePearson(
    a: number,
    aValid: number,
    b: number,
    bValid: number,
    n: number,
    outR: number,
  ): number;
  featureCorrFilter(
    X: number,
    valid: number,
    nRows: number,
    nCols: number,
    threshold: number,
    colA: number,
    colB: number,
    validA: number,
    validB: number,
    outR: number,
    outKeep: number,
  ): number;
  featureFRegression(
    X: number,
    validX: number,
    y: number,
    validY: number,
    nRows: number,
    nCols: number,
    colScratch: number,
    validScratch: number,
    outR: number,
    outScores: number,
  ): number;
  featureFClassif(
    X: number,
    validX: number,
    y: number,
    validY: number,
    nRows: number,
    nCols: number,
    nClasses: number,
    colScratch: number,
    classSums: number,
    classCounts: number,
    outScores: number,
  ): number;
  featureSelectFromScores(
    scores: number,
    nCols: number,
    mode: number,
    kOrPercentile: number,
    outKeep: number,
    orderScratch: number,
  ): number;
  featureMutualInfoDiscrete(
    xBins: number,
    xValid: number,
    y: number,
    yValid: number,
    n: number,
    nXBins: number,
    nClasses: number,
    contingency: number,
    outMi: number,
  ): number;
  featureRfeStep(
    coef: number,
    nCols: number,
    keep: number,
    step: number,
    orderScratch: number,
  ): number;
  // special extras (P-28 quantile→normal)
  // prep2.ts (Phase 5 part 2)
  statDigamma(x: number): number;
  mutualInfo(x: number, y: number, n: number, k: number, mode: number, scratch: number): number;
  chi2Scores(X: number, n: number, p: number, labels: number, c: number, scratch: number, out: number): number;
  describeMoments(x: number, n: number, out: number): number;
  classBalance(counts: number, k: number, out: number): number;
  treeImportances(nodes: number, impurities: number, nodeCount: number, roots: number, nRoots: number, nFeatures: number, scratch: number, out: number): number;
  vecExp(x: number, n: number, out: number): number;
  informationCriteria(ll: number, n: number, k: number, out: number): number;
  olsInference(X: number, y: number, w: number, n: number, p: number, intercept: number, alpha: number, scratch: number, out: number): number;
  olsInferenceScratchCells(n: number, q: number): number;
  ridgeDiagnostics(X: number, y: number, n: number, p: number, intercept: number, alphas: number, nAlphas: number, scratch: number, out: number): number;
  ridgeDiagnosticsScratchCells(n: number, p: number): number;
  centerColumns(X: number, m: number, n: number, y: number, means: number, out: number, yOut: number, yMeanOut: number): number;
  interceptFromMeans(xMeans: number, coef: number, n: number, yMean: number): number;
  logGrid(hi: number, lo: number, k: number, out: number): number;
  enetAlphaMax(Xc: number, yc: number, m: number, n: number, l1Ratio: number): number;
  logisticWaldInference(X: number, w: number, n: number, p: number, coef: number, b0: number, intercept: number, alpha: number, scratch: number, out: number): number;
  logisticSetWeights(w: number, m: number): number;
  logisticFitProx(X: number, y: number, m: number, n: number, K: number, evalMode: number, C: number, l1Ratio: number, fitIntercept: number, tol: number, maxIter: number, theta: number, scratch: number, outNIter: number): number;
  gbmSetImportanceBuffer(ptr: number, nFeat: number): void;
  agglomerativeSetMetric(m: number): number;
  cophenetCorrelation(X: number, n: number, nFeat: number, metric: number, children: number, heights: number, scratch: number, out: number): number;
  iforestSetMaxFeatures(k: number, buf: number): void;
  cartSetOptions(nodeW: number, minWeightFractionLeaf: number, maxLeafNodes: number, maxSamples: number, balancedSubsampleScratch: number): number;
  cartPruningPath(nodes: number, impurities: number, nodeW: number, nodeCount: number, root: number, scratch: number, outAlphas: number, outImp: number): number;
  treeImportancesSetNodeWeights(w: number): void;
  gbmSetOptions(weights: number, maxFeatures: number, featScratch: number, minImpurityDecrease: number, exponential: number): number;
  knnImpute(F: number, vf: number, m: number, Q: number, vq: number, n: number, p: number, k: number, weights: number, colMean: number, scratch: number, out: number, outValid: number): number;
  lofFit(F: number, m: number, p: number, k: number, scratch: number, outKdist: number, outLrd: number, outLof: number): number;
  lofScore(F: number, m: number, p: number, k: number, kdist: number, lrd: number, Q: number, n: number, scratch: number, out: number): number;
  mahalanobisFit(F: number, m: number, p: number, scratch: number, outMean: number, outPrec: number): number;
  mahalanobisDist(X: number, valid: number, n: number, p: number, mean: number, prec: number, out: number, outValid: number): number;
  smoteGenerate(M: number, m: number, p: number, k: number, nNew: number, scratch: number, out: number, outPairs: number): number;
  smoteSelectStream(stream: number): number;
  cyclicalEncode(values: number, valid: number, n: number, period: number, outSin: number, outCos: number, outValid: number): number;
  rowReduce(X: number, valid: number, n: number, p: number, kind: number, out: number, outValid: number): number;
  rowPairOp(A: number, va: number, B: number, vb: number, n: number, p: number, kind: number, out: number, outValid: number): number;
  transformRank(values: number, valid: number, n: number, method: number, pct: number, scratch: number, out: number, outValid: number): number;
  targetEncodeFit(codes: number, y: number, n: number, nCats: number, smooth: number, scratch: number, outEnc: number, outMeanVar: number): number;
  statChi2Ppf(p: number, k: number): number;
  // stats.ts (Phase 3)
  statGammaP(a: number, x: number): number;
  statGammaQ(a: number, x: number): number;
  statBetaInc(a: number, b: number, x: number): number;
  statNormCdf(z: number): number;
  statNormSf(z: number): number;
  statTCdf(t: number, df: number): number;
  statTSf(t: number, df: number): number;
  statTPpf(p: number, df: number): number;
  statFCdf(f: number, d1: number, d2: number): number;
  statFSf(f: number, d1: number, d2: number): number;
  statChi2Cdf(x: number, k: number): number;
  statChi2Sf(x: number, k: number): number;
  statShapiroWilk(x: number, n: number, scratch: number, out: number): number;
  statDagostinoK2(x: number, n: number, scratch: number, out: number): number;
  statAndersonDarling(x: number, n: number, scratch: number, out: number): number;
  statLilliefors(x: number, n: number, scratch: number, out: number): number;
  statJarqueBera(x: number, n: number, scratch: number, out: number): number;
  statDurbinWatson(e: number, n: number, out: number): number;
  statRegressionScratchCells(m: number, k: number): number;
  statBreuschPagan(e: number, X: number, m: number, k: number, scratch: number, out: number): number;
  statVif(X: number, m: number, k: number, scratch: number, out: number): number;
  statRankAverage(x: number, n: number, idx: number, out: number): number;
  statPearsonTest(x: number, y: number, n: number, out: number): number;
  statSpearmanTest(x: number, y: number, n: number, scratch: number, out: number): number;
  statKendallTauB(x: number, y: number, n: number, scratch: number, out: number): number;
  statCramersV(table: number, r: number, c: number, scratch: number, out: number): number;
  statBootstrapIndices(n: number, B: number, cont: number, out: number): number;
  statBootstrapPercentile(theta: number, B: number, cl: number, scratch: number, out: number): number;
  statBootstrapBca(theta: number, B: number, thetaHat: number, jack: number, n: number, cl: number, scratch: number, out: number): number;
  statWilsonInterval(k: number, n: number, cl: number, out: number): number;
  statAdjustPValues(p: number, m: number, method: number, idx: number, out: number): number;
  densityBandwidth(values: number, n: number, rule: number, scratch: number, outH: number): number;
  densityGaussianKde(values: number, n: number, grid: number, g: number, h: number, out: number): number;
  densityHistogram(values: number, n: number, nBins: number, outEdges: number, outCounts: number): number;
  svmGammaScale(X: number, len: number, nFeat: number): number;
  specialErfinv(x: number): number;
  specialInvNorm(p: number): number;
  // P-28 learned transforms
  fitBoxCoxLambda(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    work: number,
    outLam: number,
  ): number;
  transformBoxCox(
    values: number,
    valid: number,
    n: number,
    lam: number,
    out: number,
    outValid: number,
  ): number;
  fitYeoJohnsonLambda(
    values: number,
    valid: number,
    n: number,
    scratch: number,
    work: number,
    outLam: number,
  ): number;
  transformYeoJohnson(
    values: number,
    valid: number,
    n: number,
    lam: number,
    out: number,
    outValid: number,
  ): number;
  fitQuantileTransform(
    values: number,
    valid: number,
    n: number,
    nQuantiles: number,
    scratch: number,
    outQuantiles: number,
  ): number;
  transformQuantile(
    values: number,
    valid: number,
    n: number,
    quantiles: number,
    nQuantiles: number,
    outputKind: number,
    out: number,
    outValid: number,
  ): number;
  fitBinEdges(
    values: number,
    valid: number,
    n: number,
    nBins: number,
    strategy: number,
    scratch: number,
    outEdges: number,
    outNEdges: number,
  ): number;
  transformBin(
    values: number,
    valid: number,
    n: number,
    edges: number,
    nBins: number,
    outBins: number,
    outValid: number,
  ): number;
  // P-20 / P-17 feature engineering
  featurePolynomialPowers(
    values: number,
    valid: number,
    n: number,
    degree: number,
    out: number,
    outValid: number,
  ): number;
  featurePairwiseInteractions(
    X: number,
    valid: number,
    n: number,
    nCols: number,
    colIndices: number,
    nSel: number,
    out: number,
    outValid: number,
  ): number;
  featureLag(
    values: number,
    valid: number,
    n: number,
    lag: number,
    out: number,
    outValid: number,
  ): number;
  featureRolling(
    values: number,
    valid: number,
    n: number,
    window: number,
    minPeriods: number,
    skipMissing: number,
    kind: number,
    scratch: number,
    out: number,
    outValid: number,
  ): number;
  featureCumulative(
    values: number,
    valid: number,
    n: number,
    kind: number,
    skipMissing: number,
    out: number,
    outValid: number,
  ): number;
}

export type WasmStatus =
  | { ok: true; exports: EngineExports }
  | { ok: false; causes: string[] };
