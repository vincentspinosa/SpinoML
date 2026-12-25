/**
 * Create & Train Models `#/models` (Plan MVP Improvement M6; `#/train` still leads here). Three
 * views: Model Creation (no dataset needed), Training Configuration, and Create and Train Model.
 * "What do you want to predict?" comes first and filters the models; the target is chosen with
 * the data. The pre-flight checklist, Start Training (background job, progress, Pause / Cancel)
 * and the results are shared by both training views.
 */
import { ArtifactImport } from "../../components/ArtifactImport/ArtifactImport";
import type { ImportedItem } from "../../../registry/navigate";
import type { SessionRecord } from "../../../registry/store";
import { useEffect, useState } from "preact/hooks";
import { digits } from "../../store/display";
import { modelDefaultKey, normalizeValues, paramDefaults, softwareValues, validValues } from "../../../remembered/store";
import { ResetToDefault } from "../../components/ResetToDefault";
import { memoryNote } from "../../components/DatasetProblems";
import { metricDocHref, modelDocHref } from "../docs/reference";
import { getMetric } from "../../../metrics/registry";
import type { ExperimentResult, MetricSummary } from "../../../evaluation/protocol";
import type { AlgorithmSpec } from "../../../models/registry";
import { workflowIssues } from "../../components/workflow-issues";
import { ColumnSelector } from "../../components/ColumnSelector";
import { ParamForm } from "../../components/ParamForm";
import { ResultCard } from "../../components/ResultCard";
import { schemaOf } from "../../../pipeline/schema";
import { workspace } from "../../store/workspace";
import { wasmExports } from "../../store";
import { DatasetProblems, problemsFor, trainProblems } from "../../components/DatasetProblems";
import { navigate } from "../../router";
import { toast } from "../../store/notifications";
import * as sb from "../prepare/state";
import {
  algorithm,
  algorithmId,
  algorithms,
  blockers,
  cancelFit,
  saveModel,
  importTrainItems,
  importedModel,
  importedResults,
  returnToTrain,
  requestPause,
  pausePending,
  paused,
  resumePaused,
  discardPaused,
  downloadCheckpoint,
  detectedTask,
  experimentRoles,
  featureIds,
  featureSelector,
  fit,
  fitState,
  paramsByAlgorithm,
  paramsInForce,
  protocol,
  resolvedTaskLabel,
  setParams,
  targetChoice,
  targetId,
  targetSuggestions,
  task,
  taskChoice,
  trainData,
  trainDatasetId,
  validationDatasetId,
  validationMode,
  visibleAlgorithms,
  algorithmFits,
  answerTask,
  nonNumericFeatures,
  excludeFeatures,
  ANSWERS,
  possibleAnswers,
  predictAnswer,
  setAnswer,
  fittingTargets,
  modelConfigFile,
  trainSeed,
  saveTrainingConfig,
  trainingConfigFile,
  checkpointEveryEpochs,
  pausable,
  trainingDefaultValues,
  applyTrainingDefault,
  SOFTWARE_TRAINING_DEFAULT,
  sessionModels,
  useSessionModel,
  type PredictAnswer,
} from "./state";
import { trainingDefaultKey } from "../../../remembered/store";
import { downloadBlob, safeNamePart } from "../../download";
import { fileName, latestOf, markLatestDownloaded } from "../../download-record";
import { markDownloaded } from "../../../registry/store";
import { hrefOf, route, type RouteName } from "../../router";
import type { ParamSpec } from "../../../core/params";
import { ResultsPanel } from "./ResultsPanel";
import { Advanced, LiveLoss } from "./Advanced";
import { t } from "../../../i18n/translate";

const FAMILY_ORDER = ["classification", "regression", "clustering", "anomaly", "decomposition"] as const;

function onTrainImport(items: ImportedItem[], from: string): Promise<void> {
  return importTrainItems(items, from).then((msg) => {
    // A trained or paused model is worth reading (training starts again from scratch, or resumes).
    toast(msg, items.some((i) => i.format === "spinoml-model" || i.format === "spinoml-training-checkpoint") ? "info" : "success");
  });
}

/** Two views: Model Creation, then Train a Model (`#/models` opens the one that fits). */
type ModelView = "model_create" | "train_config";

const MODEL_TABS: Array<{ route: ModelView; labelKey: string; testId: string }> = [
  { route: "model_create", labelKey: "nav.modelCreate", testId: "model-tab-create" },
  { route: "train_config", labelKey: "nav.trainConfig", testId: "model-tab-config" },
];

function ModelTabs({ current }: { current: ModelView }) {
  return (
    <nav class="data-tabs" aria-label={t("nav.modelViews")} data-testid="model-tabs">
      {MODEL_TABS.map((n) => (
        <a key={n.route} href={hrefOf(n.route)} data-testid={n.testId} {...(current === n.route ? { "aria-current": "page" } : {})}>
          {t(n.labelKey)}
        </a>
      ))}
    </nav>
  );
}

export function TrainPage() {
  const view: RouteName = route.value.name;
  const d = trainData.value;
  // `#/models`: Train a Model when there is a dataset and a model to train, else Model Creation —
  // chosen when the page opens, so choosing a model does not switch the view under the user.
  const [opening] = useState<ModelView>(() => (d && algorithm.value ? "train_config" : "model_create"));
  const v: ModelView = view === "model_create" || view === "train_config" ? view : opening;
  return (
    <>
      <ModelTabs current={v} />
      <section class="page train-page" data-testid="train-page">
        <h1>{t(v === "model_create" ? "nav.modelCreate" : "nav.trainConfig")}</h1>
        <div class="page-topbar page-topbar-start">
          {v === "model_create" ? (
            <ArtifactImport accepted={["model"]} note={null} fileLabel={t("tp.uploadModelJson")} accept=".json,application/json" testId="train-upload" onImport={(items, from) => onTrainImport(items, from.name)} />
          ) : (
            <>
              <ArtifactImport accepted={[]} formats={["spinoml-model-config", "spinoml-model"]} wrongFile={t("tp.notModel")} note={null} fileLabel={t("tp.uploadModelJson")} accept=".json,application/json" testId="train-upload" onImport={(items, from) => onTrainImport(items, from.name)} />
              <ArtifactImport accepted={[]} formats={["spinoml-training-checkpoint"]} wrongFile={t("tp.notCheckpoint")} note={null} fileLabel={t("tp.uploadCheckpoint")} accept=".json,application/json" testId="train-upload-checkpoint" onImport={(items, from) => onTrainImport(items, from.name)} />
              <ArtifactImport accepted={[]} formats={["spinoml-training-config"]} wrongFile={t("tp.notTrainingConfig")} note={null} fileLabel={t("tp.uploadTrainingConfig")} accept=".json,application/json" testId="train-upload-config" onImport={(items, from) => onTrainImport(items, from.name)} />
            </>
          )}
        </div>
        {v === "model_create" ? <ModelCreationView /> : <TrainingConfigView />}
      </section>
    </>
  );
}

function NeedData() {
  return (
    <div data-testid="train-need-import">
      <p class="lead">{t("tp.needData")}</p>
      <button type="button" class="primary" data-testid="train-empty-import" onClick={() => ((returnToTrain.value = "train"), navigate("import"))}>
        {t("data.goImport")}
      </button>
    </div>
  );
}

/** Model Creation: the answer, the model and its settings; no dataset needed. */
function ModelCreationView() {
  const a = algorithm.value;
  const d = trainData.value;
  const cfgName = () => safeNamePart(a?.label ?? "model");
  return (
    <div class="model-create" data-testid="model-create">
      <AnswerRadios withAll />
      <ModelPicker />
      <div class="save-model save-model-actions">
        <button
          type="button"
          class="header-btn"
          disabled={!a}
          data-testid="train-save-download-model"
          onClick={() =>
            void saveModel()
              .then(() => {
                const cfg = modelConfigFile();
                if (cfg) downloadBlob(fileName({ type: "model", detail: cfgName(), ext: "json" }), `${JSON.stringify(cfg, null, 1)}\n`, "application/json");
                markLatestDownloaded("model");
                toast(t("tp.modelDownloaded"), "success");
              })
              .catch((err) => toast((err as Error).message, "error"))
          }
        >
          {t("tp.saveDownloadModel")}
        </button>
        <button
          type="button"
          class="primary"
          disabled={!a}
          data-testid={d ? "train-go-config" : "train-go-import"}
          onClick={() =>
            void saveModel()
              .then(() => {
                if (d) navigate("train_config");
                else {
                  returnToTrain.value = "train";
                  navigate("import");
                }
              })
              .catch((err) => toast((err as Error).message, "error"))
          }
        >
          {d ? t("tp.goConfig") : t("tp.goImport")}
        </button>
        <p class="hint" data-testid="train-save-note">
          {t("tp.saveModelNote")}
        </p>
      </div>
      <ImportedModelBanner />
    </div>
  );
}

/** Train a Model: a model (the one being edited, or one created in this session), then every training option. */
function TrainingConfigView() {
  const d = trainData.value;
  const a = algorithm.value;
  const models = sessionModels.value;
  if (!d) return <NeedData />;
  return (
    <div class="train-config" data-testid="train-config">
      {a ? <ResetToDefault defaultsKey={trainingDefaultKey(a.id)} form={trainingDefaultValues()} software={SOFTWARE_TRAINING_DEFAULT} onApply={applyTrainingDefault} testId="train-config-defaults" /> : null}
      <label class="field">
        <span>{t("tp.useModel")}</span>
        <select
          value={a ? "current" : ""}
          data-testid="train-config-model"
          onChange={(e) => {
            const v = (e.currentTarget as HTMLSelectElement).value;
            if (!v || v === "current") return;
            void useSessionModel(v)
              .then((miss) => toast(miss.length ? t("tp.modelLoadedMissing", { miss: miss.join("; ") }) : t("tp.modelLoaded", { name: algorithm.value?.label ?? "" }), miss.length ? "warning" : "success"))
              .catch((err) => toast((err as Error).message, "error"));
          }}
        >
          {a ? <option value="current">{t("tp.modelCurrent", { name: a.label })}</option> : <option value="">{t("tp.modelNone")}</option>}
          {models.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name ?? r.title}
            </option>
          ))}
        </select>
        <a href={hrefOf("model_create")} class="link-btn" data-testid="train-config-create">
          {t("tp.createModel")}
        </a>
      </label>
      <ImportedModelBanner />
      <DataSection />
      <SeedAndCheckpoints />
      <Advanced />
      <SaveConfigBar />
      <Preflight />
      <FitBar legend={t("tp.fitLegendConfig")} />
      <PausedPanel />
      <Results />
    </div>
  );
}

/** Seed and Download Training Configuration (under the data choices). */
/**
 * The task, only when Model Creation's answer does not set it: pre-set to what the target's type
 * says (changeable), or a choice to make when the target holds whole numbers (classes or quantities).
 */
function TaskSelect({ det, target }: { det: NonNullable<typeof detectedTask.value>; target: string }) {
  const c = taskChoice.value;
  const value = c.mode === "manual" && c.value ? c.value : det.ambiguous ? "" : det.value;
  return (
    <div class="train-task" data-testid="train-task">
      <label class="field">
        <span>{t("tp.task")}</span>
        <select value={value} data-testid="train-task-select" onChange={(e) => {
          const v = (e.currentTarget as HTMLSelectElement).value as "regression" | "classification" | "";
          taskChoice.value = v ? { mode: "manual", value: v } : { mode: "auto", value: null };
        }}>
          {value === "" ? <option value="">{t("auto.choose")}</option> : null}
          <option value="classification">{t("tp.task.classification")}</option>
          <option value="regression">{t("tp.task.regression")}</option>
        </select>
      </label>
      <p class={det.ambiguous && value === "" ? "hint status-warn" : "hint"} data-testid="train-task-note">
        {det.ambiguous
          ? value === ""
            ? t("tp.task.ask", { name: target })
            : t(value === "classification" ? "tp.task.chosenCategory" : "tp.task.chosenQuantity", { name: target })
          : t(det.value === "classification" ? "tp.task.detectedCategory" : "tp.task.detectedQuantity", { name: target })}
      </p>
    </div>
  );
}

/** The seed, and for models that can pause (MLP) how often a checkpoint file is saved. */
function SeedAndCheckpoints() {
  const a = algorithm.value;
  const every = checkpointEveryEpochs.value;
  return (
    <div class="seed-row" data-testid="train-seed-row">
      <div>
        <label class="field">
          <span>{t("tp.seed")}</span>
          <input type="text" inputMode="numeric" class="narrow" value={trainSeed.value} data-testid="train-seed" onInput={(e) => (trainSeed.value = (e.currentTarget as HTMLInputElement).value.trim())} />
        </label>
        <p class="hint">{t("tp.seed.help")}</p>
      </div>
      {a && pausable.value ? (
        <div data-testid="train-checkpoints">
          <label class="field">
            <span>{t("tp.cp.every")}</span>
            <span class="inline-input">
              <input
                type="number"
                min={0}
                step={1}
                class="narrow"
                value={every}
                data-testid="train-checkpoint-every"
                onChange={(e) => (checkpointEveryEpochs.value = Math.max(0, Math.round(Number((e.currentTarget as HTMLInputElement).value) || 0)))}
              />{" "}
              {t("tp.cp.epochs")}
            </span>
          </label>
        </div>
      ) : null}
    </div>
  );
}

function SaveConfigBar() {
  const a = algorithm.value;
  return (
    <div class="save-model" data-testid="train-config-bar">
      <button
        type="button"
        class="header-btn"
        data-testid="train-save-config"
        onClick={() =>
          void saveTrainingConfig()
            .then((r) => {
              // One JSON file (Upload Training Configuration reads it back); the model has its own download.
              const cfg = trainingConfigFile();
              if (!cfg) throw new Error("Choose a dataset first.");
              const name = fileName({ type: "training-config", subject: cfg.datasetName, detail: cfg.model?.algorithmLabel ?? null, ext: "json" });
              downloadBlob(name, JSON.stringify(cfg, null, 2), "application/json");
              const rec = r ?? latestOf("trainingConfig");
              if (rec) markDownloaded([rec.id]);
              return name;
            })
            .then((name) => toast(t("dl.done", { name }), "success"))
            .catch((err) => toast((err as Error).message, "error"))
        }
      >
        {t("tp.saveConfig")}
      </button>
    </div>
  );
}

/** "What do you want to predict?": answers the dataset allows (Model Creation: all, plus Show all models). */
function AnswerRadios({ withAll = false }: { withAll?: boolean }) {
  const d = trainData.value;
  const allowed = withAll ? ANSWERS : possibleAnswers.value;
  const hidden = ANSWERS.filter((x) => !allowed.includes(x));
  const cur = predictAnswer.value;
  return (
    <fieldset class="step-section answer" data-testid="train-answer">
      <legend>{t("tp.ask")}</legend>
      {allowed.map((x) => (
        <label key={x} class="param-check">
          <input type="radio" name="predict-answer" checked={cur === x} data-testid={`train-answer-${x}`} onChange={() => setAnswer(x)} />
          {t(`tp.ans.${x}`)}
        </label>
      ))}
      {withAll ? (
        <label class="param-check">
          <input type="radio" name="predict-answer" checked={cur === null} data-testid="train-answer-all" onChange={() => setAnswer(null)} />
          {t("tp.ans.all")}
        </label>
      ) : null}
      {d && hidden.length && !withAll ? (
        <p class="hint" data-testid="train-answer-hidden">
          {t("tp.noFit", { answers: hidden.map((x) => t(`tp.ans.${x}`)).join("; ") })}
        </p>
      ) : null}
    </fieldset>
  );
}

/** The model select (filtered by the answer), its card, Early stopping, its settings and their remembered values. */
function ModelPicker() {
  const a = algorithm.value;
  const d = trainData.value;
  const [view, setView] = useState<"basic" | "full">("basic");
  const groups = FAMILY_ORDER.map((f) => ({ family: f, list: visibleAlgorithms.value.filter((x) => x.family === f) })).filter((g) => g.list.length);
  const es = a ? earlyStoppingSpecs(a) : null;
  const shown = a ? a.params.filter((p) => !es?.some((x) => x.name === p.name)) : [];
  return (
    <>
      <label class="field">
        <span>{t("tp.algorithm")}</span>
        <select
          value={algorithmId.value ?? ""}
          data-testid="train-algorithm"
          onChange={(e) => {
            const v = (e.currentTarget as HTMLSelectElement).value;
            algorithmId.value = v || null;
          }}
        >
          <option value="">{t("auto.choose")}</option>
          {groups.map((g) => (
            <optgroup key={g.family} label={t(`tp.family.${g.family}`)}>
              {g.list.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.label}
                </option>
              ))}
            </optgroup>
          ))}
          {a && !visibleAlgorithms.value.includes(a) ? <option value={a.id}>{a.label}</option> : null}
        </select>
      </label>
      {a ? <AlgorithmCard a={a} /> : null}
      {a && es ? <EarlyStopping a={a} specs={es} /> : null}
      {a && shown.length ? (
        <fieldset class="step-section">
          <legend>{t("tp.params")}</legend>
          <ResetToDefault defaultsKey={modelDefaultKey(a.id)} form={normalizeValues(paramsInForce(a), a.params)} software={softwareValues(a.params)} onApply={(v) => setParams(a.id, { ...(paramsByAlgorithm.value[a.id] ?? {}), ...validValues(v, a.params) })} testId="train-defaults" />
          <ParamForm specs={shown} values={paramsByAlgorithm.value[a.id] ?? {}} onChange={(v) => setParams(a.id, { ...(paramsByAlgorithm.value[a.id] ?? {}), ...v })} personalDefaults={paramDefaults(modelDefaultKey(a.id), a.params)} docsHref={modelDocHref(a.id)} columns={d ? d.dataset.columns.map((c) => ({ id: c.meta.id, name: c.meta.name })) : []} view={view} onViewChange={setView} testId="train-params" />
        </fieldset>
      ) : null}
    </>
  );
}

/** Gradient boosting's early stopping as a checkbox + Patience (nIterNoChange: empty = off). The MLP's are ordinary basic settings. */
export function earlyStoppingSpecs(a: AlgorithmSpec): ParamSpec[] | null {
  const n = a.params.find((p) => p.name === "nIterNoChange");
  if (!n) return null;
  return [n, ...a.params.filter((p) => p.name === "tol" || p.name === "validationFraction")];
}

function EarlyStopping({ a, specs }: { a: AlgorithmSpec; specs: ParamSpec[] }) {
  const values = paramsInForce(a);
  const n = values.nIterNoChange as number | null | undefined;
  const on = n !== null && n !== undefined;
  const set = (patch: Record<string, unknown>) => setParams(a.id, { ...(paramsByAlgorithm.value[a.id] ?? {}), ...patch });
  const rest = specs.filter((p) => p.name !== "nIterNoChange").map((p) => ({ ...p, basic: true }));
  return (
    <fieldset class="step-section" data-testid="train-early-stopping">
      <legend>{t("tp.earlyStopping")}</legend>
      <label class="param-check">
        <input type="checkbox" checked={on} data-testid="train-early-stopping-on" onChange={(e) => set({ nIterNoChange: (e.currentTarget as HTMLInputElement).checked ? 10 : null })} />
        {t("tp.earlyStopping")}
      </label>
      {on ? (
        <>
          <label class="field">
            <span>{t("tp.patience")}</span>
            <input type="number" min={1} step={1} class="narrow" value={n ?? 10} data-testid="train-patience" onChange={(e) => set({ nIterNoChange: Math.max(1, Math.round(Number((e.currentTarget as HTMLInputElement).value) || 1)) })} />
          </label>
          <p class="hint">{t("tp.patience.help")}</p>
          <ParamForm specs={rest} values={paramsByAlgorithm.value[a.id] ?? {}} onChange={(v) => set(v)} personalDefaults={paramDefaults(modelDefaultKey(a.id), a.params)} docsHref={modelDocHref(a.id)} columns={[]} view="basic" onViewChange={() => undefined} testId="train-es" />
        </>
      ) : null}
    </fieldset>
  );
}


function AlgorithmCard({ a }: { a: AlgorithmSpec }) {
  // Model Creation needs no dataset: the model fits or not the answer to "What do you want to
  // predict?" (no answer: every model). Whether it fits the data is checked before training.
  const ans = predictAnswer.value;
  const fits = ans ? algorithmFits(a, answerTask(ans)) : true;
  return (
    <div class="algo-card" data-testid="train-algo-card">
      <p>
        {a.doc.summary}{" "}
        <a href={modelDocHref(a.id)} data-testid="train-algo-docs">
          {t("docs.more")}
        </a>
      </p>
      <p class="algo-badges">
        <span class="badge">{t(`tp.family.${a.family}`)}</span>
        {a.scaleSensitive ? <span class="badge badge-warn">{t("tp.badge.scale")}</span> : null}
        {a.supports.proba ? <span class="badge">{t("tp.badge.proba")}</span> : null}
        {a.supports.sampleWeight ? <span class="badge">{t("tp.badge.weights")}</span> : null}
        {!a.supports.predictsNewData ? <span class="badge badge-warn">{t("tp.badge.noPredict")}</span> : null}
      </p>
      {a.doc.reference ? <p class="hint">{t("sb.reference", { ref: a.doc.reference })}</p> : null}
      {!fits ? <p class="status-warn">{t("tp.mismatch")}</p> : null}
    </div>
  );
}

function DataSection() {
  const ws = workspace.value;
  const d = trainData.value!;
  const p = protocol.value;
  const set = (patch: Partial<typeof p>) => (protocol.value = { ...p, ...patch });
  const roleCol = (role: string) => d.dataset.columns.find((c) => (experimentRoles.value ?? d.roles)[c.meta.id] === role);
  const pct = (x: number | undefined, dflt: number) => Math.round((x ?? dflt) * 100);
  return (
    <fieldset class="train-section" data-testid="train-data">
      <legend>{t("tp.data")}</legend>
      <label class="field">
        <span>{t("tp.trainOn")}</span>
        <select value={d.entry.id} data-testid="train-dataset" onChange={(e) => (trainDatasetId.value = (e.currentTarget as HTMLSelectElement).value)}>
          {ws.order.map((id) => (
            <option key={id} value={id}>
              {ws.datasets.get(id)!.name}
            </option>
          ))}
        </select>
      </label>
      <p class="hint">
        {t("data.list.rowsCols", { rows: d.dataset.rowIds.length, cols: d.dataset.columns.length })}{" "}
        <button type="button" class="link-btn" data-testid="train-import-file" onClick={() => ((returnToTrain.value = "train"), navigate("import"))}>
          {t("tp.importFile")}
        </button>
      </p>
      <DatasetProblems name={d.entry.name} problems={problemsFor(d.entry, () => trainProblems(d.dataset, wasmExports(), { features: featureIds.value, target: targetId.value, scaleSensitive: algorithm.value?.scaleSensitive ?? false }))} testId="train-dataset-problems" />
      <TargetAndFeatures />


      <div role="radiogroup" aria-label={t("tp.validation")} class="train-val-mode">
        <label class="param-check">
          <input type="radio" name="val-mode" checked={validationMode.value === "split"} data-testid="train-val-split" onChange={() => (validationMode.value = "split")} />
          {t("tp.val.split")}
        </label>
        <label class="param-check">
          <input type="radio" name="val-mode" checked={validationMode.value === "dataset"} data-testid="train-val-dataset" onChange={() => (validationMode.value = "dataset")} />
          {t("tp.val.dataset")}
        </label>
      </div>

      {validationMode.value === "dataset" ? (
        <label class="field">
          <span>{t("tp.val.datasetPick")}</span>
          <select value={validationDatasetId.value ?? ""} data-testid="train-val-dataset-pick" onChange={(e) => (validationDatasetId.value = (e.currentTarget as HTMLSelectElement).value || null)}>
            <option value="">{t("auto.choose")}</option>
            {ws.order
              .filter((id) => id !== d.entry.id)
              .map((id) => (
                <option key={id} value={id}>
                  {ws.datasets.get(id)!.name}
                </option>
              ))}
          </select>
          <button type="button" class="link-btn" data-testid="train-import-val-file" onClick={() => ((returnToTrain.value = "validation"), navigate("import"))}>
            {t("tp.importFile")}
          </button>
        </label>
      ) : (
        <div class="protocol" data-testid="train-protocol">
          <label class="field">
            <span>{t("tp.protocol")}</span>
            <select value={p.kind} data-testid="train-protocol-kind" onChange={(e) => set({ kind: (e.currentTarget as HTMLSelectElement).value as typeof p.kind })}>
              {(["holdout", "kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "leave_one_out", "temporal", "time_series_cv", "none"] as const).map((k) => (
                <option key={k} value={k}>
                  {t(`tp.proto.${k}`)}
                </option>
              ))}
            </select>
          </label>
          <p class="hint">{t(`tp.proto.${p.kind}.help`)}</p>
          {p.kind === "holdout" || p.kind === "temporal" ? (
            <label>
              {t("tp.testShare")} <input type="number" min={5} max={60} step={1} class="narrow" value={pct(p.test, 0.2)} data-testid="train-test-pct" onChange={(e) => set({ test: Math.min(60, Math.max(5, Number((e.currentTarget as HTMLInputElement).value) || 20)) / 100 })} /> %
            </label>
          ) : null}
          {["kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "time_series_cv"].includes(p.kind) ? (
            <label>
              {t("tp.folds")} <input type="number" min={2} max={20} step={1} class="narrow" value={p.nFolds ?? 5} data-testid="train-folds" onChange={(e) => set({ nFolds: Math.min(20, Math.max(2, Number((e.currentTarget as HTMLInputElement).value) || 5)) })} />
            </label>
          ) : null}
          {p.kind === "repeated_kfold" ? (
            <label>
              {t("tp.repeats")} <input type="number" min={2} max={20} step={1} class="narrow" value={p.nRepeats ?? 3} onChange={(e) => set({ nRepeats: Math.min(20, Math.max(2, Number((e.currentTarget as HTMLInputElement).value) || 3)) })} />
            </label>
          ) : null}
          {p.kind === "holdout" && task.value === "classification" ? (
            <label class="param-check">
              <input type="checkbox" checked={p.stratify !== false} data-testid="train-stratify" onChange={(e) => set({ stratify: (e.currentTarget as HTMLInputElement).checked })} />
              {t("tp.stratify")}
            </label>
          ) : null}
          {p.kind === "group_kfold" && !roleCol("group") ? <p class="status-warn">{t("tp.needRole", { role: t("role.group") })}</p> : null}
          {(p.kind === "temporal" || p.kind === "time_series_cv") && !roleCol("time") ? <p class="status-warn">{t("tp.needRole", { role: t("role.time") })}</p> : null}
        </div>
      )}
      <p class="output-notice" data-testid="train-test-note">{t("tp.keepTest")}</p>
    </fieldset>
  );
}

/** The target (only columns that fit the answer), the task when the target leaves it open, and the features. */
function TargetAndFeatures() {
  const d = trainData.value!;
  const suggestions = targetSuggestions(d.dataset);
  const det = detectedTask.value;
  const ans = predictAnswer.value;
  const options = fittingTargets(d.dataset, ans);
  return (
    <>
      {ans !== "none" ? (
        <label class="field">
          <span>{t("tp.target")}</span>
          <select
            value={targetId.value ?? ""}
            data-testid="train-target"
            onChange={(e) => {
              const v = (e.currentTarget as HTMLSelectElement).value;
              targetChoice.value = v || null;
              if (!ans) taskChoice.value = { mode: "auto", value: null };
            }}
          >
            <option value="">{t("tp.noTarget")}</option>
            {options.map((c) => (
              <option key={c.meta.id} value={c.meta.id}>
                {c.meta.name}
                {suggestions.includes(c.meta.id) && c.meta.id !== targetId.value ? ` — ${t("tp.suggested")}` : ""}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <p class="hint">{t("tp.unsupervised")}</p>
      )}
      {!targetId.value && ans !== "none" && suggestions.length ? (
        <p class="hint" data-testid="train-target-suggestion">
          {t("tp.suggestion", { names: suggestions.map((id) => d.dataset.columns.find((c) => c.meta.id === id)!.meta.name).join(", ") })}
        </p>
      ) : null}
      {targetId.value && !ans && det ? <TaskSelect det={det} target={d.dataset.columns.find((c) => c.meta.id === targetId.value)?.meta.name ?? ""} /> : null}
      <fieldset class="step-section">
        <legend>{t("tp.features", { n: featureIds.value.length })}</legend>
        <ColumnSelector context="features" schema={schemaOf(d.dataset)} roles={experimentRoles.value ?? d.roles} value={featureSelector.value} onChange={(s) => (featureSelector.value = s)} testId="train-features" />
      </fieldset>
    </>
  );
}

function Preflight() {
  const d = trainData.value!;
  const b = blockers.value;
  const a = algorithm.value;
  const target = targetId.value;
  const feats = featureIds.value;
  // Non-numeric features are a blocker (with their fixes), not an information line.
  const issues = workflowIssues(d.dataset, wasmExports(), { features: feats, target, scaleSensitive: a?.scaleSensitive ?? false }, t).filter((x) => x.id !== "non_numeric");
  const featCols = d.dataset.columns.filter((c) => feats.includes(c.meta.id));
  const fixWith = (opId: string, cols: string[]) => {
    const cur = sb.scriptInput.value;
    if (sb.script.value.steps.length && cur && cur.entry.id !== d.entry.id) sb.newEmptyScript();
    sb.setInput(d.entry.id, d.entry.activeVersion);
    sb.addStep(opId, { columns: cols, at: sb.script.value.steps.length });
    navigate("prepare");
    toast(t("tp.fixAdded"), "info");
  };
  const fixes: Record<string, (() => void) | null> = {
    missing: () => fixWith("impute_simple", featCols.filter((c) => c.valid.some((v) => !v)).map((c) => c.meta.id)),
    non_numeric: () => fixWith("one_hot", featCols.filter((c) => !["Integer", "Float", "Boolean"].includes(c.meta.storedType)).map((c) => c.meta.id)),
    unscaled: () => fixWith("scale_standard", featCols.filter((c) => c.meta.storedType === "Integer" || c.meta.storedType === "Float").map((c) => c.meta.id)),
    imbalance: () => {
      protocol.value = { ...protocol.value, kind: protocol.value.kind === "holdout" ? "holdout" : "stratified_kfold", stratify: true };
      toast(t("tp.fixStratified"), "info");
    },
  };
  // Pre-operation warning (F-32): the training data against the size warnings; it does not block.
  const mem = memoryNote(d.dataset);
  if (!b.length && !issues.length && !mem.warn) return <p class="status-ok preflight-ok" data-testid="train-preflight">{t("tp.ready")}</p>;
  return (
    <section class="preflight" data-testid="train-preflight" aria-labelledby="tp-pre-title">
      <h2 id="tp-pre-title">{t("tp.preflight")}</h2>
      <ul>
        {mem.warn ? (
          <li class="status-warn" data-testid="train-memory-warn">
            {t("tp.memoryWarn", { size: mem.size, warn: mem.warn })}
          </li>
        ) : null}
        {b.map((x) => (
          <li key={x.id} class="status-err" data-testid={`train-block-${x.id}`}>
            {x.text}
            {x.id === "non_numeric" ? (
              <>
                {" "}
                <button type="button" class="link-btn" data-testid="train-fix-non_numeric" onClick={() => fixes.non_numeric!()}>
                  {t("tp.fix.non_numeric")}
                </button>{" "}
                <button type="button" class="link-btn" data-testid="train-fix-leave-out" onClick={() => excludeFeatures(nonNumericFeatures.value.map((c) => c.meta.id))}>
                  {t("tp.fix.leaveOut")}
                </button>
              </>
            ) : null}
          </li>
        ))}
        {issues.map((x) => (
          <li key={x.id} class={x.severity === "warning" ? "status-warn" : "hint"} data-testid={`train-issue-${x.id}`}>
            {x.text}{" "}
            {fixes[x.id] ? (
              <button type="button" class="link-btn" data-testid={`train-fix-${x.id}`} onClick={() => fixes[x.id]!()}>
                {t(`tp.fix.${x.id}`)}
              </button>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

function FitBar({ legend }: { legend?: string }) {
  const f = fitState.value;
  const running = f?.status === "running";
  return (
    <div class="run-bar">
      {legend ? (
        <p class="hint run-bar-note" data-testid="train-fit-legend">
          {legend}
        </p>
      ) : null}
      <button type="button" class="primary" disabled={running || blockers.value.length > 0} data-testid="train-fit" onClick={() => void fit().catch((err) => toast((err as Error).message, "error"))}>
        {t("tp.fit")}
      </button>
      {running ? (
        <>
          <span role="status" data-testid="train-progress">
            {f!.progress ? t("tp.progress", { stage: f!.progress.label ?? f!.progress.stage, done: f!.progress.done, total: f!.progress.total }) : t("sb.starting")}
          </span>
          {f!.job && f!.pausable ? (
            <button type="button" class="header-btn" data-testid="train-pause" disabled={pausePending.value} onClick={requestPause}>
              {pausePending.value ? t("tp.pausing") : t("tp.pause")}
            </button>
          ) : null}
          {f!.job ? (
            <button type="button" class="header-btn" data-testid="train-cancel" onClick={cancelFit}>
              {t("common.cancel")}
            </button>
          ) : null}
        </>
      ) : null}
      {running && f!.configSkippedSameAs ? (
        <p class="hint" data-testid="train-config-skipped">
          {t("tp.configSkipped", { time: new Date(f!.configSkippedSameAs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) })}
        </p>
      ) : null}
      {running && f!.loss ? (
        <div class="live-loss">
          <LiveLoss loss={f!.loss} />
        </div>
      ) : null}
    </div>
  );
}

/** A paused training: resume, download its checkpoint, or discard it. */
function PausedPanel() {
  const p = paused.value;
  const f = fitState.value;
  if (!p || f?.status === "running") return null;
  const cp = p.checkpoint;
  const at = cp.partial;
  return (
    <div class="callout paused-panel" role="status" data-testid="train-paused">
      <p>
        <strong>{t("tp.paused.title", { label: p.label })}</strong>{" "}
        {at ? t(cp.finished.length ? "tp.paused.atDone" : "tp.paused.at", { epoch: at.state.epoch, epochs: at.state.epochs, fit: at.index + 1, done: cp.finished.length }) : null}
      </p>
      <p class="hint">{t("tp.paused.help")}</p>
      <div class="export-buttons">
        <button type="button" class="primary" data-testid="train-resume" onClick={() => void resumePaused().catch((err) => toast((err as Error).message, "error"))}>
          {t("tp.resume")}
        </button>
        <button type="button" class="header-btn" data-testid="train-download-checkpoint" onClick={() => downloadCheckpoint(cp)}>
          {t("tp.cp.download")}
        </button>
        <button type="button" class="header-btn" data-testid="train-discard-paused" onClick={discardPaused}>
          {t("tp.paused.discard")}
        </button>
      </div>
    </div>
  );
}

function fmt(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return String(v);
  // Results show two digits fewer than the display precision.
  return Math.abs(v) >= 1000 || Number.isInteger(v) ? String(Number(v.toPrecision(digits()))) : v.toPrecision(Math.max(2, digits() - 2));
}

function cell(s: MetricSummary | undefined): string {
  if (!s || s.mean === null) return "—";
  return s.n > 1 && s.std !== null ? `${fmt(s.mean)} ± ${fmt(s.std)}` : fmt(s.mean);
}

export function MetricsTable({ r, evalLabel }: { r: ExperimentResult; evalLabel: Record<string, string> }) {
  const sets = Object.keys(r.summary);
  const metrics = [...new Set(sets.flatMap((s) => Object.keys(r.summary[s] ?? {})))];
  // Baselines are scored on the evaluation sets only: no empty baseline columns.
  const baseSets = sets.filter((s) => Object.values(r.baselineSummary[s] ?? {}).some((x) => x.mean !== null));
  if (!metrics.length) return <p class="hint">{t("tp.noMetrics")}</p>;
  const label = (id: string) => {
    try {
      const m = getMetric(id);
      return `${m.label}${m.direction === "higher" ? " ↑" : m.direction === "lower" ? " ↓" : ""}`;
    } catch {
      return id;
    }
  };
  return (
    <div class="table-scroll">
      <table class="profile-table metrics-table" data-testid="train-metrics">
        <thead>
          <tr>
            <th scope="col">{t("tp.metric")}</th>
            {sets.map((s) => (
              <th key={s} scope="col">
                {evalLabel[s] ?? s}
              </th>
            ))}
            {baseSets.map((s) => (
              <th key={`b-${s}`} scope="col" class="baseline-col">
                {t("tp.baseline", { set: evalLabel[s] ?? s })}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {metrics.map((m) => (
            <tr key={m}>
              <th scope="row" title={(() => { try { return getMetric(m).doc.formula; } catch { return ""; } })()}>
                <a href={metricDocHref(m)}>{label(m)}</a>
              </th>
              {sets.map((s) => (
                <td key={s}>{cell(r.summary[s]?.[m])}</td>
              ))}
              {baseSets.map((s) => (
                <td key={`b-${s}`} class="baseline-col">
                  {cell(r.baselineSummary[s]?.[m])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Results() {
  const f = fitState.value;
  if ((!f || f.status !== "done") && importedResults.value) return <ImportedResultsPanel />;
  if (!f || f.status === "running") return null;
  if (f.status === "paused") return null;
  if (f.status === "cancelled") return <p class="status-warn" data-testid="train-cancelled">{t("tp.cancelled")}</p>;
  if (f.status === "failed")
    return (
      <ResultCard title={t("tp.failed")} status="error" testId="train-failed">
        <p>{f.error}</p>
      </ResultCard>
    );
  const r = f.result!;
  const algo = (() => {
    try {
      return algorithms.value.find((x) => x.id === r.algorithmId)?.label ?? r.algorithmId;
    } catch {
      return r.algorithmId;
    }
  })();
  const n = r.splits.length;
  return (
    <ResultCard
      title={t("tp.done", { algo, data: f.datasetName })}
      status={r.warnings.length || r.checks.length ? "warning" : "success"}
      testId="train-result"
      facts={[
        { label: t("tp.fact.task"), value: resolvedTaskLabel(r.task) },
        { label: t("tp.fact.protocol"), value: t(`tp.proto.${r.protocol.kind}`) + (n > 1 ? ` (${n})` : "") },
        { label: t("tp.fact.trainRows"), value: String(r.final.nTrainRows) },
        { label: t("tp.fact.features"), value: String(r.featureNames.length) },
        { label: t("tp.fact.converged"), value: r.final.converged === null ? "—" : r.final.converged ? t("param.yes") : t("param.no") },
        { label: t("sb.time"), value: `${Math.round(r.timings.totalMs)} ms` },
      ]}
    >
      <p class="train-log" data-testid="train-log">
        {t("tp.fitted", { algo: r.algorithmId, rows: r.final.nTrainRows })}
      </p>
      <MetricsTable r={r} evalLabel={f.evalLabel} />
      <p class="hint">{n > 1 ? t("tp.metricsCv", { n }) : t("tp.metricsOnce")}</p>
      {r.warnings.map((w) => (
        <p key={w} class="status-warn">
          {w}
        </p>
      ))}
      {r.checks.map((c) => (
        <p key={c.message} class="status-warn">
          {c.message}
        </p>
      ))}
      <ResultsPanel r={r} />
    </ResultCard>
  );
}

/** Save / load a configuration (algorithm, settings, target, task, features left out, evaluation). */

/** A trained model loaded from a file (MVP plan M3.5): marked "trained", usable in Predict. */
function ImportedModelBanner() {
  const m = importedModel.value;
  if (!m) return null;
  const det = m.file.details;
  return (
    <div class="callout imported-model" data-testid="train-imported-model">
      <p>
        <span class="badge">{t("tp.trainedBadge")}</span> <strong>{m.file.manifest.algorithmId}</strong> — {t("tp.importedFrom", { from: m.from })}
      </p>
      <p class="hint">
        {t("tp.importedFacts", { target: m.file.targetName || "—", n: m.file.featureNames.length, rows: det?.nTrainRows ?? "?" })}
      </p>
    </div>
  );
}

/** Outputs + metrics loaded from files: the metrics table and the evaluated sets. */
function ImportedResultsPanel() {
  const r = importedResults.value!;
  const m = r.metrics;
  return (
    <section class="results" data-testid="train-imported-results">
      <h2>{t("tp.importedResults", { from: r.from })}</h2>
      {m ? <MetricsTable r={{ summary: m.summary, baselineSummary: m.baselineSummary } as unknown as ExperimentResult} evalLabel={m.evalSetNames ?? {}} /> : null}
      {r.outputs ? (
        <ul class="hint" data-testid="train-imported-sets">
          {r.outputs.sets.map((s) => (
            <li key={s.name}>{t("tp.importedSet", { name: s.name, n: s.rowIds.length })}</li>
          ))}
        </ul>
      ) : null}
      <button type="button" class="link-btn" onClick={() => (importedResults.value = null)}>
        {t("tp.unload")}
      </button>
    </section>
  );
}
