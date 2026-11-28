import { useEffect, useState } from "react";
import { Input, Label } from "@yuhuanowo/yunui";
import { Search } from "lucide-react";
import { type Connection } from "./api";
import { isUnsupported, searchHub, type HubResult } from "./admin-models-api";
import { detailText } from "./errors";
import { number } from "./ui";
import { t } from "./i18n/index.ts";

/** Find a model on the Hugging Face hub and put its repository into the download form. Hidden on an engine without the route. */
export function HubSearch({
  connection,
  online,
  onPick,
}: {
  connection: Connection;
  online: boolean;
  onPick: (repo: string) => void;
}) {
  const [text, setText] = useState("");
  const [results, setResults] = useState<HubResult[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [missing, setMissing] = useState(false);
  const q = text.trim();
  useEffect(() => {
    if (q.length < 2 || !online) {
      setResults(null);
      setError(null);
      return;
    }
    const ctl = new AbortController();
    const id = setTimeout(() => {
      searchHub(connection, q, ctl.signal)
        .then((r) => {
          setResults(r);
          setError(null);
        })
        .catch((e: unknown) => {
          if (ctl.signal.aborted) return;
          if (isUnsupported(e)) setMissing(true);
          else setError(e);
        });
    }, 400);
    return () => {
      clearTimeout(id);
      ctl.abort();
    };
  }, [q, online, connection]);
  if (missing) return null;
  return (
    <div className="space-y-1.5" data-testid="hub-search">
      <Label htmlFor="dl-hub-search">{t("downloads.hub.label")}</Label>
      <div className="relative">
        <Search
          size={14}
          aria-hidden="true"
          className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground"
        />
        <Input
          id="dl-hub-search"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={t("downloads.hub.placeholder")}
          autoComplete="off"
          spellCheck={false}
          className="pl-9"
          disabled={!online}
        />
      </div>
      {error != null && (
        <p className="text-xs text-error" role="status">
          {detailText(error) || t("downloads.hub.failed")}
        </p>
      )}
      {results && results.length === 0 && (
        <p className="text-xs text-muted-foreground" role="status">
          {t("downloads.hub.none")}
        </p>
      )}
      {results && results.length > 0 && (
        <ul className="max-h-64 divide-y divide-border overflow-y-auto rounded-xl border border-border">
          {results.map((r) => (
            <li key={r.repo}>
              <button
                type="button"
                onClick={() => {
                  onPick(r.repo);
                  setText("");
                }}
                className="flex w-full flex-wrap items-baseline gap-x-3 gap-y-0.5 px-3 py-2 text-left text-sm hover:bg-muted"
              >
                <span className="min-w-0 break-all font-medium">{r.repo}</span>
                <span className="ml-auto text-xs tabular-nums text-muted-foreground">
                  {r.downloads != null &&
                    t("downloads.hub.downloads", {
                      n: number(r.downloads, 0),
                    })}
                  {r.likes != null &&
                    ` · ${t("downloads.hub.likes", { n: number(r.likes, 0) })}`}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
