/**
 * Before a picture is drawn from the chat: whether the picture model fits in memory now, and when it does not, which
 * loaded model has to go. The person chooses; nothing is unloaded on its own from here.
 */
import { useEffect, useRef, useState } from "react";
import { Button } from "@yuhuanowo/yunui";
import { Banner } from "@yuhuanowo/yunui/patterns";
import { getFit } from "../admin-models-api.ts";
import { loadModel, unloadModel, type Connection } from "../api";
import { t } from "../i18n/index.ts";
import { modelLabel, sizeGb, type Engine } from "../ui";

type Fit = { verdict: string; wouldEvict: readonly string[] };

export default function DrawFit({
  connection,
  engine,
  image,
  answering,
  onBlock,
  onOff,
}: {
  connection: Connection;
  engine: Engine;
  /** The picture model. */
  image: string;
  /** The chat model that calls the tool; "" when no chat model is needed (a direct change). */
  answering: string;
  /** While true a message must not be sent: the choice has not been made. */
  onBlock: (blocked: boolean) => void;
  /** Put the picture tool (or the change) away. */
  onOff: () => void;
}) {
  const models = engine.status?.models ?? [];
  const row = models.find((m) => m.id === image);
  const loaded = !!row?.loaded;
  const loading = !!row?.loading;
  const held = models
    .filter((m) => m.loaded && m.id !== image)
    .map((m) => m.id)
    .join("\n");
  // null: not asked yet; "unknown": the engine cannot say
  const [fit, setFit] = useState<Fit | "unknown" | null>(null);
  const [busy, setBusy] = useState(false);
  /** Why the last load or unload did not happen, in the engine's words. */
  const [failed, setFailed] = useState("");
  useEffect(() => {
    if (loaded) return setFit(null);
    const c = new AbortController();
    getFit(connection, image, c.signal).then(
      (f) => !c.signal.aborted && setFit(typeof f === "string" ? "unknown" : f),
      () => !c.signal.aborted && setFit("unknown"),
    );
    return () => c.abort();
  }, [connection.baseUrl, connection.token, image, loaded, held]);
  const known = fit && fit !== "unknown" ? fit : null;
  const evict = known?.wouldEvict ?? [];
  const never = known?.verdict === "wont_fit";
  // the chat tool only draws with a loaded model: nothing is sent until it is
  const blocked = !loaded;
  const block = useRef(onBlock);
  block.current = onBlock;
  useEffect(() => {
    block.current(blocked);
    return () => block.current(false);
  }, [blocked]);
  const act = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setFailed("");
    try {
      await work();
    } catch (e) {
      const x = e as { detail?: unknown; message?: string };
      setFailed(
        typeof x.detail === "string" && x.detail
          ? x.detail
          : (x.message ?? String(e)),
      );
    } finally {
      await engine.refresh();
      setBusy(false);
    }
  };
  // room for it and nothing to put out: load it, once
  const tried = useRef("");
  const free = !!known && !never && !evict.length;
  useEffect(() => {
    if (!free || loaded || loading || tried.current === image) return;
    tried.current = image;
    void act(() => loadModel(connection, image, {}));
  }, [free, loaded, loading, image]);
  if (loaded || !fit) return null;
  const name = modelLabel(image);
  const size = sizeGb(row?.size_gb);
  const off = (
    <Button size="sm" variant="ghost" onClick={onOff}>
      {t("playground.fit.off")}
    </Button>
  );
  const load = (label: string) => (
    <Button
      size="sm"
      variant="secondary"
      disabled={busy || loading}
      onClick={() => void act(() => loadModel(connection, image, {}))}
    >
      {label}
    </Button>
  );
  return (
    <Banner
      className="mb-2"
      tone={evict.length || never || failed ? "warning" : "info"}
      title={
        busy || loading
          ? t("playground.fit.loading", { name })
          : failed
            ? t("playground.fit.failed", { name })
            : never
              ? t("playground.fit.never", { name, size })
              : evict.length
                ? t("playground.fit.needs", {
                    name,
                    size,
                    others: evict.map(modelLabel).join(t("playground.fit.and")),
                  })
                : t(known ? "playground.fit.fits" : "playground.fit.unknown", {
                    name,
                    size,
                  })
      }
      description={
        failed && !busy && !loading
          ? failed
          : answering && evict.includes(answering)
            ? t("playground.fit.answering", { name: modelLabel(answering) })
            : undefined
      }
      actions={
        <div className="flex flex-wrap justify-end gap-1">
          {never ? null : evict.length ? (
            <>
              {load(t("playground.fit.unloadThose"))}
              {held
                .split("\n")
                .filter((id) => id && !(evict.length === 1 && id === evict[0]))
                .map((id) => (
                  <Button
                    key={id}
                    size="sm"
                    variant="outline"
                    disabled={busy || loading}
                    onClick={() => void act(() => unloadModel(connection, id))}
                  >
                    {t("playground.fit.unload", { name: modelLabel(id) })}
                  </Button>
                ))}
            </>
          ) : (
            load(t("playground.fit.loadNow"))
          )}
          {off}
        </div>
      }
    />
  );
}
