/** `spinoml/models`: Model, the model classes, training and search. */
export { Model, TrainingRun, SearchRun, type AlgorithmInfo, type SearchResult, type TrainLifecycleOptions } from "./model";
export type { TrainingCheckpointInfo, CheckpointOptions } from "./training-run";
export { TrainedModel, TrainingResult, type ModelIdentity, type EvalSetView, type TrainingOutputSet, type TrainingResultJson } from "./trained";
export type { MetricSummary } from "../../../src/evaluation/protocol";
export type { MetricTask } from "../../../src/metrics/registry";
export type { PredictionPair } from "../../../src/predictions/compare-new-data";
export type { PredictionRunFile } from "../../../src/registry/formats";
export type { TrainOptions, ProtocolOptions, TrainingProtocolKind as ProtocolKind, TrainingProgress, PreflightReport } from "./train";
export type { SearchOptions, SearchRange, SearchTrialView } from "./search";
export type { RunState, TrainingEvents } from "./run";
export type { TrainingFiles, TrainingFilesInput, UploadedOutputSet } from "./training-files";
export { predictMany, compareModels, PredictionRun, type ModelComparison, type ModelOutput, type ModelOutputJson, type PredictOptions, type MetricView, type RankingView } from "./predict";
export type { InputColumn, ModelInputSchema } from "./input-schema";
export { describeModel, listMetrics, type ModelInfo, type MetricInfo } from "./describe";
export type { ParameterInfo } from "../internal/describe";
export * from "./classes.generated";
