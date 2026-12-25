/**
 * Bridge for the pre-shell pages (UI plan U3.4): their long engine calls run as jobs in the
 * worker. When the job ends while the user is on another page, a toast says so and offers to go back.
 */
import { submit, JobCancelledError, type Job } from "./index";
import { route, navigate, type RouteName } from "../router";
import { toast } from "../store/notifications";
import { t } from "../../i18n/translate";

export async function runEngineJob<T>(kind: string, payload: unknown, label: string): Promise<T> {
  const origin = route.value;
  const job: Job<T> = submit<T>(kind, payload, { label, origin: origin.path });
  const elsewhere = () => route.value.path !== origin.path;
  try {
    const r = await job.result;
    if (elsewhere()) toast(t("jobs.doneElsewhere", { label }), "success", { label: t("jobs.open"), run: () => navigate(origin.name as RouteName) });
    return r;
  } catch (e) {
    if (!(e instanceof JobCancelledError) && elsewhere()) toast(t("jobs.failedElsewhere", { label }), "error", { label: t("jobs.open"), run: () => navigate(origin.name as RouteName) });
    throw e;
  }
}
