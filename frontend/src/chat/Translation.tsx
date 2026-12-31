/** A translation under the message it is of: streamed, in a language of choice, with the original a press away. */
import { useSyncExternalStore } from "react";
import { Alert, Button, Picker } from "@yuhuanowo/yunui";
import { getLocale, t } from "../i18n/index.ts";
import { useTaiwan } from "../zh-tw.ts";
import AnswerMarkdown from "./AnswerMarkdown";
import {
  closeTranslation,
  LANGUAGES,
  retranslate,
  subscribe,
  translationOf,
  type Language,
} from "./translate.ts";

export default function Translation({ id }: { id: string }) {
  const now = useSyncExternalStore(subscribe, () => translationOf(id));
  const running = now?.state === "running";
  const text = useTaiwan(now?.text ?? "", !running && now?.lang === "zh-TW");
  if (!now) return null;
  return (
    <section
      className="border-hairline mt-2 border-t pt-2"
      aria-label={t("playground.translate.title")}
      data-testid="translation"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Picker
          className="w-40"
          aria-label={t("playground.translate.into")}
          value={now.lang}
          searchable={false}
          options={Object.keys(LANGUAGES).map((value) => ({
            value,
            label:
              new Intl.DisplayNames([getLocale()], { type: "language" }).of(
                value,
              ) ?? value,
          }))}
          onChange={(lang: string) => retranslate(id, lang as Language)}
        />
        <Button size="sm" variant="ghost" onClick={() => closeTranslation(id)}>
          {t(
            running
              ? "playground.translate.cancel"
              : "playground.translate.original",
          )}
        </Button>
      </div>
      {now.text ? (
        <AnswerMarkdown content={text} streaming={running} />
      ) : (
        running && (
          <p className="text-muted-foreground text-sm" aria-live="polite">
            {t("playground.translate.running")}
          </p>
        )
      )}
      {now.state === "failed" && (
        <Alert
          variant="error"
          title={t("playground.translate.failed")}
          actions={
            <Button size="sm" variant="outline" onClick={() => retranslate(id)}>
              {t("playground.translate.retry")}
            </Button>
          }
        >
          {now.error}
        </Alert>
      )}
    </section>
  );
}
