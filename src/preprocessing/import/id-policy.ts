/** ID-column deletion policy — never automatic (owner lock). */
export type IdColumnPolicy = "do_not_delete" | "delete_selected";

export const DEFAULT_ID_COLUMN_POLICY: IdColumnPolicy = "do_not_delete";
