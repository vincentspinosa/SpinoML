/**
 * Profiling summary table (F-36). It is a table, not a chart: it left the chart registry
 * (engines plan 8.1, V-D4). The legacy Charts page still renders it through charts/compute.
 */
export { computeProfileTable } from "../charts/compute";
export type { ProfileTableChart as ProfileTable } from "../charts/types";
