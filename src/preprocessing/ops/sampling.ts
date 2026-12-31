/** The factory values of the sampling of rows: fixed, never inferred from the dataset. */

export const FACTORY_SAMPLE = {
  fraction: 0.1,
  minRows: 1,
  seed: 0n,
  withReplacement: false,
} as const;
