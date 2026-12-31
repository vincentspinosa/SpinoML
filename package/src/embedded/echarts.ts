/**
 * Loads ECharts. In the repository the sources import it themselves; the package build replaces
 * both this module and their imports, so that ECharts is only loaded when a chart is drawn.
 */
export async function loadEcharts(): Promise<void> {}
