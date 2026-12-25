export {
  EXPRESSION_ALLOWLIST,
  parseExpression,
  type ParsedExpression,
} from "./parse";
export { compileAst, type CompiledExpression } from "./compile";
export {
  evaluateExpression,
  evaluateExpressionScalar,
  type ExpressionColumnInput,
  type ExpressionEvalResult,
} from "./evaluate";
export { OP, UNARY_FN_OPS, BINARY_OP } from "./opcodes";
export {
  EXPRESSION_ALLOWLIST_GROUPS,
  applyExpressionColumn,
  classifyExpressionError,
  expressionAllowlistSorted,
  previewExpression,
  prepareExpression,
  type ExpressionPreviewResult,
  type ExpressionUiError,
} from "./apply";
