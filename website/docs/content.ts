/**
 * Documentation content: hand-written Markdown under `docs/<locale>/`, bundled at build time.
 * A page missing in a locale falls back to English.
 */
import accuracy from "./en/accuracy.md";
import dataFiles from "./en/data-files.md";
import dataPreparation from "./en/data-preparation.md";
import info from "./en/info.md";
import install from "./en/install.md";
import integrateBackgroundJobs from "./en/integrate/background-jobs.md";
import integrateBundlers from "./en/integrate/bundlers.md";
import integrateDeploy from "./en/integrate/deploy.md";
import integrateDisplay from "./en/integrate/display.md";
import integrateElectron from "./en/integrate/electron.md";
import integrateHttpApi from "./en/integrate/http-api.md";
import integrateJsonRows from "./en/integrate/json-rows.md";
import integrateNextjs from "./en/integrate/nextjs.md";
import integrateOverview from "./en/integrate/overview.md";
import integratePerformance from "./en/integrate/performance.md";
import integrateStorage from "./en/integrate/storage.md";
import integrateValidation from "./en/integrate/validation.md";
import modelsEvaluation from "./en/models-evaluation.md";
import modelsMetrics from "./en/models-metrics.md";
import modelsPredictions from "./en/models-predictions.md";
import scikitLearn from "./en/scikit-learn.md";
import start from "./en/start.md";

export const DOC_FILES: Record<string, Record<string, string>> = {
  en: {
    accuracy,
    "data-files": dataFiles,
    "data-preparation": dataPreparation,
    info,
    install,
    "integrate/background-jobs": integrateBackgroundJobs,
    "integrate/bundlers": integrateBundlers,
    "integrate/deploy": integrateDeploy,
    "integrate/display": integrateDisplay,
    "integrate/electron": integrateElectron,
    "integrate/http-api": integrateHttpApi,
    "integrate/json-rows": integrateJsonRows,
    "integrate/nextjs": integrateNextjs,
    "integrate/overview": integrateOverview,
    "integrate/performance": integratePerformance,
    "integrate/storage": integrateStorage,
    "integrate/validation": integrateValidation,
    "models-evaluation": modelsEvaluation,
    "models-metrics": modelsMetrics,
    "models-predictions": modelsPredictions,
    "scikit-learn": scikitLearn,
    start,
  },
};

/** The Markdown of a page in this locale, else in English ("" when it does not exist). */
export function docText(path: string, locale = "en"): string {
  return DOC_FILES[locale]?.[path] ?? DOC_FILES.en![path] ?? "";
}
