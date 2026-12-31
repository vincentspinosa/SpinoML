/** The Lasso as the package fits it: coordinate descent with an L1 ratio of 1. */
import { FACTORY_LASSO, fitElasticNet, type EnetFitResult } from "../../src/engine/enet-api";
import type { EngineExports } from "../../src/engine/types";

export const fitLasso = (ex: EngineExports, X: number[], y: number[], nFeatures: number, options: Omit<Parameters<typeof fitElasticNet>[4], "l1Ratio"> = {}): EnetFitResult =>
  fitElasticNet(ex, X, y, nFeatures, { ...FACTORY_LASSO, ...options, l1Ratio: 1 });
