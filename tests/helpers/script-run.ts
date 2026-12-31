/** A prepared script run, in this thread (the package runs it in a worker). */
import type { EngineExports } from "../../src/engine/types";
import type { ScriptRunPayload } from "../../src/workflow/script-run";
import { runPipeline, type RunResult } from "../../src/pipeline/executor";

export function runScriptPayload(ex: EngineExports, payload: ScriptRunPayload): Promise<RunResult> {
  return runPipeline(ex, payload.input, payload.roles, payload.pipeline, {
    datasets: new Map(Object.entries(payload.others)),
    keepStepOutputs: payload.keep,
    ...(payload.untilStep !== undefined ? { untilStep: payload.untilStep } : {}),
  });
}
