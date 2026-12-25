/**
 * The views of the Data page (Plan MVP Improvement M4.1): Import · Preprocessing · Fix Dataset · Datasets, always
 * shown, the current one marked. The views are routes (Back / Forward work) and their state lives
 * in the store.
 */
import { computed, effect, signal } from "@preact/signals";
import { route, hrefOf, DATA_ROUTES, type RouteName } from "../router";
import { DATA_TABS } from "./nav";
import { workspace } from "../store/workspace";
import { t } from "../../i18n/translate";

type DataView = "import" | "prepare" | "fix" | "data";
const KEY = "spinoml.dataView";

function readLast(): DataView | null {
  try {
    const v = globalThis.localStorage?.getItem(KEY);
    return v === "import" || v === "prepare" || v === "fix" || v === "data" ? v : null;
  } catch {
    return null;
  }
}

/** The Data view used last (kept across reloads). */
export const lastDataView = signal<DataView | null>(readLast());

effect(() => {
  const r = route.value.name;
  if (!DATA_ROUTES.includes(r) || r === lastDataView.peek()) return;
  lastDataView.value = r as DataView;
  try {
    globalThis.localStorage?.setItem(KEY, r);
  } catch {
    /* private mode: the session still remembers it */
  }
});

/** Where "Data" leads: Import while the session has no dataset, else the last view, else Preprocessing. */
export const dataEntry = computed<RouteName>(() => (workspace.value.order.length ? (lastDataView.value ?? "prepare") : "import"));

export function DataTabs() {
  const current = route.value.name;
  // Every view is always one click away (Plan MVP Improvement M4.1); the current one is marked.
  return (
    <nav class="data-tabs" aria-label={t("nav.dataViews")} data-testid="data-tabs">
      {DATA_TABS.map((n) => (
        <a key={n.testId} href={hrefOf(n.route)} data-testid={n.testId} {...(current === n.route ? { "aria-current": "page" } : {})}>
          {t(n.labelKey)}
        </a>
      ))}
    </nav>
  );
}
