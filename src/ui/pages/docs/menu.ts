/**
 * Documentation menu (MVP plan M7.1, M7.3): the sections in menu order, each with its Markdown
 * file, and the generated topics (one per preprocessing step, model and chart).
 */
import { getOperation, hasOperation } from "../../../pipeline/registry";
import { listAlgorithms, type TaskFamily } from "../../../models/registry";
import { listCharts } from "../../../charts/registry";
import "../../../charts/specs";
import "../../../models/specs";
import "../../../pipeline/ops";
import { CATEGORIES } from "../prepare/categories";
import { t } from "../../../i18n/translate";
import type { DocSection } from "./reference";

export interface MenuTopic {
  topic: string;
  title: string;
  group: string;
}
export interface MenuSection {
  section: DocSection;
  title: string;
  /** Markdown of the section's page (its introduction when it has topics). */
  file: string;
  /** Markdown wrapping each topic's generated block. */
  topicFile?: string;
  topics: MenuTopic[];
}

const FAMILY_LABEL: Record<TaskFamily, string> = {
  classification: "Classification",
  regression: "Regression",
  clustering: "Clustering",
  anomaly: "Anomaly detection",
  decomposition: "Dimensionality reduction",
};

export function docsMenu(): MenuSection[] {
  const sec = (section: DocSection, file: string, topics: MenuTopic[] = [], topicFile?: string): MenuSection => ({ section, title: t(`docs.section.${section}`), file, ...(topicFile ? { topicFile } : {}), topics });
  const ops = CATEGORIES.flatMap((c) => c.ops.filter(hasOperation).map((id) => ({ topic: id, title: getOperation(id).label, group: t(c.labelKey) })));
  const models = listAlgorithms().map((a) => ({ topic: a.id, title: a.label, group: FAMILY_LABEL[a.family] ?? a.family }));
  const charts = listCharts().map((c) => ({ topic: c.kind, title: c.label, group: c.inputs.needs.every((n) => n === "dataset") ? "Data charts" : "Model charts" }));
  return [
    sec("start", "start"),
    sec("data", "data"),
    sec("preprocess", "preprocess/intro", ops, "preprocess/topic"),
    sec("models", "models/intro", models, "models/topic"),
    sec("train", "train"),
    sec("predict", "predict"),
    sec("visualize", "visualize/intro", charts, "visualize/topic"),
    sec("accounts", "accounts"),
    sec("local", "local"),
    sec("cloud", "cloud"),
    sec("accuracy", "accuracy"),
    sec("info", "info"),
  ];
}
