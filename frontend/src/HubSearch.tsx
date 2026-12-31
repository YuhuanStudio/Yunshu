import { useEffect, useState } from "react";
import { Card, Input, ListItem, Field, StateMessage } from "@yuhuanowo/yunui";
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
    <div data-testid="hub-search">
      <Field id="dl-hub-search" label={t("downloads.hub.label")}>
        {/* YunUI's own icon slot: the field's label and ids reach the input itself */}
        <Input
          icon={<Search size={14} />}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={t("downloads.hub.placeholder")}
          autoComplete="off"
          spellCheck={false}
          disabled={!online}
        />
      </Field>
      {error != null && (
        <StateMessage
          size="line"
          status="error"
          role="status"
          title={detailText(error) || t("downloads.hub.failed")}
        />
      )}
      {results && results.length === 0 && (
        <StateMessage
          size="line"
          role="status"
          title={t("downloads.hub.none")}
        />
      )}
      {results && results.length > 0 && (
        <Card className="mt-1 max-h-64 overflow-y-auto">
          <div className="p-1">
            <ul>
              {results.map((r) => (
                <li key={r.repo}>
                  <ListItem
                    type="button"
                    onClick={() => {
                      onPick(r.repo);
                      setText("");
                    }}
                    className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5"
                  >
                    <span className="min-w-0 break-all font-medium">
                      {r.repo}
                    </span>
                    <span className="ml-auto text-xs tabular-nums text-muted-foreground">
                      {r.downloads != null &&
                        t("downloads.hub.downloads", {
                          n: number(r.downloads, 0),
                        })}
                      {r.likes != null &&
                        ` · ${t("downloads.hub.likes", { n: number(r.likes, 0) })}`}
                    </span>
                  </ListItem>
                </li>
              ))}
            </ul>
          </div>
        </Card>
      )}
    </div>
  );
}
