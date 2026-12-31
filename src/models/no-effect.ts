/**
 * Options that would change nothing in this training, although they were given: said, never silent.
 * (`dependsOn`, in the specifications, covers the options that need one value of another option.)
 */
import type { AlgorithmSpec } from "./registry";
import { resolveParams, type ParamValues } from "../core/params";

type Rule = { options: string[]; useless: (p: ParamValues, task: string | null) => boolean; why: string };

const EARLY = { options: ["validationFraction", "tol"], useless: (p: ParamValues) => p.nIterNoChange === null, why: "it applies only with early stopping: give nIterNoChange too" };
const RULES: Record<string, Rule[]> = {
  mlp: [
    { options: ["loss", "quantile", "huberDelta"], useless: (_p, task) => task === "classification", why: "it is for predicting a number, and this target is a class: use classificationLoss" },
    { options: ["classificationLoss", "focalGamma", "labelSmoothing"], useless: (_p, task) => task === "regression", why: "it is for predicting a class, and this target is a number: use loss" },
    { options: ["warmupStartFactor"], useless: (p) => p.warmupEpochs === 0, why: "it applies only with a warm-up: give warmupEpochs too" },
    { options: ["nesterov", "dampening"], useless: (p) => p.optimizer === "sgd" && p.momentum === 0, why: "it applies only with a momentum: give momentum too, for example 0.9" },
    { options: ["alphaDropout"], useless: (p) => p.dropout === 0 && !(p.layerDropout as number[]).some((x) => x > 0), why: "it applies only with a dropout: give dropout too" },
  ],
  gradient_boosting_regressor: [EARLY],
  gradient_boosting_classifier: [EARLY],
  lasso: [{ options: ["seed"], useless: (p) => p.selection !== "random" && p.alphaSelection !== "cv", why: 'nothing is drawn at random, unless selection is "random" or alphaSelection "cv"' }],
};

/** The options given with another value than the default, and that nothing reads. `searched`: the options that a search varies. */
export function uselessOptions(spec: AlgorithmSpec, given: ParamValues, task: string | null, searched: readonly string[] = []): string[] {
  const p = resolveParams(spec.params, given);
  return (RULES[spec.id] ?? []).flatMap((r) =>
    searched.length || !r.useless(p, task) ? [] : r.options.filter((o) => given[o] !== undefined && String(given[o]) !== String(spec.params.find((x) => x.name === o)?.default)).map((o) => `"${o}" would change nothing: ${r.why}.`),
  );
}
