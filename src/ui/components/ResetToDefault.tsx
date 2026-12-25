/**
 * The one "Reset to default" of a main element (a script, a model, a training or prediction
 * configuration, a plot): forgets the values remembered from the last use and puts the software's
 * values back. Its label reads "default", and "modified" as soon as one value differs from the
 * software's. `form` and `software` are full values; `onApply` puts values into the
 * form (the caller revives them for its fields).
 */
import { canonicalJson } from "../../registry/canonical";
import { rememberedValues, resetToSoftware, type DefaultKey } from "../../remembered/store";
import { t } from "../../i18n/translate";

export interface ResetToDefaultProps {
  defaultsKey: DefaultKey;
  form: Record<string, unknown>;
  software: Record<string, unknown>;
  onApply(values: Record<string, unknown>): void;
  testId?: string;
}

export function ResetToDefault({ defaultsKey, form, software, onApply, testId = "reset-default" }: ResetToDefaultProps) {
  const remembered = defaultsKey in rememberedValues.value;
  const modified = canonicalJson(form) !== canonicalJson(software);
  return (
    <div class="defaults-bar" data-testid={testId} data-state={modified ? "modified" : "default"}>
      <p class="hint">
        <span class={`modified-mark${modified ? "" : " is-default"}`} data-testid={`${testId}-state`}>
          {modified ? t("remember.modified") : t("remember.default")}
        </span>
      </p>
      <button
        type="button"
        class="header-btn"
        disabled={!modified && !remembered}
        data-testid={`${testId}-reset`}
        onClick={() => {
          resetToSoftware(defaultsKey);
          onApply(software);
        }}
      >
        {t("remember.reset")}
      </button>
    </div>
  );
}
