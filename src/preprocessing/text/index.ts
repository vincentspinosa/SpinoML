/**
 * P-19 text-derived features — closed catalogue, no NLP vectorization.
 */

export {
  TEXT_DERIVED_OPS,
  textLength,
  textMissingFlag,
  textEquals,
  textInList,
  textStartsWith,
  textEndsWith,
  textContains,
  textTrim,
  textLower,
  textUpper,
  textSplitPart,
  type TextDerivedOp,
  type TextSeries,
  type BoolSeries,
  type IntSeries,
} from "./derive";

export {
  deriveTextLength,
  deriveTextMissingFlag,
  deriveTextEquals,
  deriveTextInList,
  deriveTextPrefix,
  deriveTextSuffix,
  deriveTextContains,
  applyTextTrim,
  applyTextLower,
  applyTextUpper,
  deriveTextSplitPart,
} from "./column";
