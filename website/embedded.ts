/** The accuracy results that the build of the website puts in the page (validation/summary.json, trimmed); null outside the build. */
declare const __SPINOM_VALIDATION__: unknown;

function validation(): unknown {
  try {
    return __SPINOM_VALIDATION__;
  } catch {
    return null;
  }
}
export const VALIDATION_SUMMARY: unknown = validation();
