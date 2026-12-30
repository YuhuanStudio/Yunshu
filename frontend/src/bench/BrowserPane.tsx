import { useEffect, useRef, useState } from "react";
import { Button, IconButton, Input, StateMessage } from "@yuhuanowo/yunui";
import {
  ArrowLeft,
  ArrowRight,
  ExternalLink,
  Globe,
  RotateCw,
} from "lucide-react";
import { t } from "../i18n/index.ts";
import { toAddress } from "./address.ts";
import { goTo, step } from "./store.ts";

const openOutside = (url: string) =>
  window.open(url, "_blank", "noopener,noreferrer");

/** An address bar over a sandboxed frame. Where the frame went by itself cannot be seen from here. */
export function BrowserPane({
  id,
  history,
  at,
}: {
  id: string;
  history: string[];
  at: number;
}) {
  const url = history[at] ?? "";
  const [value, setValue] = useState(url);
  const [bad, setBad] = useState(false);
  const [round, setRound] = useState(0);
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => {
    setValue(url);
    setBad(false);
  }, [url]);
  const go = () => {
    const next = toAddress(value);
    setBad(!next);
    if (!next) return;
    if (next === url) setRound((n) => n + 1);
    else goTo(id, next);
    setValue(next);
    field.current?.blur();
  };
  // the console's own address must not reach the console from inside the frame
  const own = url && new URL(url).origin === location.origin;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        className="flex items-center gap-1 px-3 py-2"
        data-testid="browser-bar"
      >
        <IconButton
          size="sm"
          label={t("bench.back")}
          disabled={at <= 0}
          icon={<ArrowLeft size={16} />}
          onClick={() => step(id, -1)}
        />
        <IconButton
          size="sm"
          label={t("bench.forward")}
          disabled={at >= history.length - 1}
          icon={<ArrowRight size={16} />}
          onClick={() => step(id, 1)}
        />
        <IconButton
          size="sm"
          label={t("bench.reload")}
          disabled={!url}
          icon={<RotateCw size={16} />}
          onClick={() => setRound((n) => n + 1)}
        />
        <div className="min-w-0 flex-1">
          <Input
            ref={field}
            aria-label={t("bench.address")}
            placeholder={t("bench.address")}
            aria-invalid={bad || undefined}
            spellCheck={false}
            autoComplete="off"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onFocus={(e) => e.target.select()}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing) return;
              if (e.key === "Enter") {
                e.preventDefault();
                go();
              }
              if (e.key === "Escape") setValue(url);
            }}
          />
        </div>
        <IconButton
          size="sm"
          label={t("bench.external")}
          disabled={!url}
          icon={<ExternalLink size={16} />}
          onClick={() => openOutside(url)}
        />
      </div>
      {bad && (
        <p role="alert" className="px-3 pb-2 text-xs text-error">
          {t("bench.badAddress")}
        </p>
      )}
      {url ? (
        <>
          <p className="px-3 pb-2 text-xs text-muted-foreground">
            {t("bench.framed")}{" "}
            <Button
              variant="link"
              className="h-auto p-0 align-baseline text-xs underline"
              onClick={() => openOutside(url)}
            >
              {t("bench.external")}
            </Button>
          </p>
          <iframe
            key={`${url}:${round}`}
            title={t("work.bench.browser")}
            src={url}
            sandbox={
              own
                ? "allow-scripts allow-forms"
                : "allow-scripts allow-forms allow-popups allow-same-origin"
            }
            referrerPolicy="no-referrer"
            className="min-h-0 flex-1 border-t border-border"
          />
        </>
      ) : (
        <div className="flex min-h-0 flex-1 items-center justify-center p-4">
          <StateMessage
            size="panel"
            icon={<Globe />}
            title={t("work.bench.browserEmpty")}
            description={t("work.bench.browserHelp")}
            action={
              <Button
                size="sm"
                variant="secondary"
                onClick={() => field.current?.focus()}
              >
                {t("work.bench.browserOpen")}
              </Button>
            }
          />
        </div>
      )}
    </div>
  );
}
