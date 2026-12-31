import { t } from "./i18n/index.ts";
import { useState } from "react";
import {
  FolderOpen,
  Pin,
  PinOff,
  Play,
  Power,
  Square,
  Zap,
} from "lucide-react";
import {
  Alert,
  Button,
  DropdownMenuItem,
  IconButton,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@yuhuanowo/yunui";
import { fetchStatus, loadModel, warmupModel, type Connection } from "./api";
import { runningOn } from "./drain.ts";
import { DrainChoice } from "./DrainChoice";
import { getFit, UNSUPPORTED, type FitResult } from "./admin-models-api";
import { FitPanel, FitVerdict } from "./FitPanel";
import { Reasoned } from "./Reasoned";
import { markLoading } from "./loading-clock";
import { ModelManagement } from "./ModelManagement";
import { runsAlone, supportsChat, type Model } from "./ui";
import { fitVerdict } from "./memory-api";
import { loadListed } from "./local-models";
import { copyText } from "./secure-context.ts";
import { FitHint } from "./FitHint";

export type Perform = (
  key: string,
  action: () => Promise<unknown>,
) => Promise<void>;

/** Test / warm up / load / unload / manage for one model; shared by the table and the detail view. */
export function ModelActions({
  model,
  connection,
  online,
  busy,
  perform,
  test,
  requestUnload,
  freeGb,
  page = false,
  compact = false,
  deletable = true,
  pin,
}: {
  model: Model;
  connection: Connection;
  online: boolean;
  busy: string | null;
  perform: Perform;
  test: (id: string) => void;
  requestUnload: (model: Model, button: HTMLButtonElement) => void;
  /** Free GB from the memory ledger; undefined when the server has no ledger. Informs only. */
  freeGb?: number | null;
  /** The model page's action row (Yunxin's header rhythm): a primary "Try in Playground", outline Warm up / Load / Unload / Pin. */
  page?: boolean;
  /** A table row: one ghost icon button for the primary action (Test, or Load when not loaded) and the rest in the "..." menu. */
  compact?: boolean;
  /** The engine deletes only what is in its own models folder. */
  deletable?: boolean;
  /** Keep this one at the top of the list (this browser only). */
  pin?: { on: boolean; toggle: () => void };
}) {
  const quiet = page ? "outline" : "secondary";
  const unsupported =
    model.support?.tier === "not_supported"
      ? t("models.detail.facts.unsupported")
      : null;
  const [checking, setChecking] = useState(false),
    [review, setReview] = useState<FitResult | null>(null),
    [running, setRunning] = useState(0);
  const load = () => {
    markLoading(model.id, true);
    void perform(`load:${model.id}`, () => loadListed(connection, model));
  };
  /** Dry-run the load first; only a tight or failing verdict stops to ask. */
  async function startLoad() {
    setChecking(true);
    try {
      const v = await getFit(connection, model.id);
      // anything that does not simply fit beside what is loaded is said first
      if (
        v !== UNSUPPORTED &&
        !v.loaded &&
        (v.verdict !== "fits" || v.wouldEvict.length > 0)
      ) {
        // unknown running work reads as none: the server still refuses to unload a busy model
        setRunning(
          await fetchStatus(connection).then(
            (s) => runningOn(s, v.wouldEvict).length,
            () => 0,
          ),
        );
        setReview(v);
        return;
      }
    } catch {
      // the check is advisory: a failed dry run never blocks loading
    } finally {
      setChecking(false);
    }
    load();
  }
  const broken = model.disk?.problem
    ? t("models.local.incompleteReason")
    : null;
  const more =
    model.disk || pin ? (
      <>
        {pin && (
          <DropdownMenuItem onSelect={pin.toggle}>
            {pin.on ? <PinOff size={14} /> : <Pin size={14} />}
            {pin.on ? t("models.list.unpin") : t("models.list.pin")}
          </DropdownMenuItem>
        )}
        {model.disk && (
          <DropdownMenuItem onSelect={() => void copyText(model.disk!.path)}>
            <FolderOpen size={14} />
            {t("models.local.copyPath")}
          </DropdownMenuItem>
        )}
      </>
    ) : undefined;
  const fit =
    !model.loaded && !model.loading && freeGb !== undefined
      ? fitVerdict(model.size_gb, freeGb)
      : null;
  const dialog = (
    <Dialog open={!!review} onOpenChange={(o) => !o && setReview(null)}>
      <DialogContent closeLabel={t("models.fit.close")}>
        <DialogTitle>
          {t("models.fit.dialogTitle", { id: model.id })}
        </DialogTitle>
        <DialogDescription asChild>
          <div>{review && <FitVerdict fit={review} />}</div>
        </DialogDescription>
        {review && (
          <div className="mt-4 space-y-4">
            <FitPanel fit={review} />
            {running > 0 && (
              <Alert variant="warning" data-testid="load-running">
                {t("models.drain.running", { n: running })}
              </Alert>
            )}
          </div>
        )}
        <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
          <Button size="sm" variant="ghost" onClick={() => setReview(null)}>
            {t("models.fit.cancel")}
          </Button>
          {running > 0 && review && review.verdict !== "wont_fit" ? (
            <DrainChoice
              connection={connection}
              ids={review.wouldEvict}
              running={running}
              waitLabel={t("models.drain.loadAfter")}
              interruptLabel={t("models.drain.loadNow")}
              onReady={() => {
                setReview(null);
                load();
              }}
            />
          ) : (
            <Button
              disabledReason={
                review?.verdict === "wont_fit"
                  ? t("models.fit.wontReason")
                  : undefined
              }
              size="sm"
              disabled={review?.verdict === "wont_fit"}
              onClick={() => {
                setReview(null);
                load();
              }}
            >
              {t(
                review?.verdict === "fits"
                  ? "models.actions.load"
                  : "models.fit.loadAnyway",
              )}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
  if (compact) {
    const loadReason = !online
      ? t("models.actions.offlineReason")
      : unsupported
        ? unsupported
        : broken
          ? broken
          : model.loading
            ? t("models.actions.loadingReason")
            : busy
              ? t("models.actions.busyReason")
              : null;
    const unloadReason = model.pinned
      ? t("models.actions.pinnedReason")
      : model.loading
        ? t("models.actions.loadingReason")
        : !online
          ? t("models.actions.offlineReason")
          : busy
            ? t("models.actions.busyReason")
            : null;
    return (
      <div className="flex items-center justify-end gap-0.5 whitespace-nowrap">
        {model.loaded ? (
          <IconButton
            size="sm"
            tooltip={false}
            disabled={!online || !supportsChat(model)}
            label={t("models.actions.test")}
            title={
              supportsChat(model)
                ? t("models.actions.testTitleChat")
                : t("models.actions.testTitleApi")
            }
            icon={<Play />}
            onClick={() => test(model.id)}
          />
        ) : !runsAlone(model) ? null : (
          <Reasoned reason={loadReason}>
            <IconButton
              size="sm"
              tooltip={false}
              disabled={
                !online ||
                !!busy ||
                !!unsupported ||
                !!broken ||
                model.loading ||
                checking
              }
              label={t("models.actions.load")}
              title={unsupported ?? fit?.text ?? t("models.actions.load")}
              icon={<Power />}
              onClick={() => void startLoad()}
            />
          </Reasoned>
        )}
        <ModelManagement
          connection={connection}
          modelId={model.id}
          disabled={!online || !!busy || model.loading}
          perform={perform}
          deletable={deletable}
          extraItems={
            model.loaded ? (
              <>
                <DropdownMenuItem
                  disabled={!online || !!busy}
                  onSelect={() =>
                    void perform(`warmup:${model.id}`, () =>
                      warmupModel(connection, {
                        model: model.id,
                        max_tokens: 1,
                      }),
                    )
                  }
                >
                  <Zap size={14} />
                  {t("models.actions.warmup")}
                </DropdownMenuItem>
                <DropdownMenuItem
                  disabled={!!unloadReason}
                  title={unloadReason ?? undefined}
                  onSelect={(e) => {
                    const trigger = document.querySelector<HTMLButtonElement>(
                      `[data-model-row="${CSS.escape(model.id)}"] [aria-haspopup="menu"]`,
                    );
                    requestUnload(
                      model,
                      trigger ?? (e.currentTarget as HTMLButtonElement),
                    );
                  }}
                >
                  <Square size={14} />
                  {t("models.actions.unload")}
                </DropdownMenuItem>
                {more}
              </>
            ) : (
              more
            )
          }
        />
        {dialog}
      </div>
    );
  }
  return (
    <div
      className={
        page ? "flex flex-wrap gap-2.5" : "flex flex-wrap items-center gap-1"
      }
    >
      <div
        className={
          page
            ? "flex flex-wrap gap-2.5"
            : "flex flex-nowrap items-center gap-1 whitespace-nowrap"
        }
      >
        {model.loaded ? (
          <>
            <Button
              variant={page ? "default" : "secondary"}
              size="sm"
              disabled={!online || !supportsChat(model)}
              title={
                supportsChat(model)
                  ? t("models.actions.testTitleChat")
                  : t("models.actions.testTitleApi")
              }
              onClick={() => test(model.id)}
            >
              {page && <Play size={15} />}
              {page
                ? t("models.detail.tryPlayground")
                : t("models.actions.test")}
            </Button>
            <Button
              variant={quiet}
              size="sm"
              disabled={!online || !!busy}
              onClick={() =>
                void perform(`warmup:${model.id}`, () =>
                  warmupModel(connection, { model: model.id, max_tokens: 1 }),
                )
              }
            >
              <Zap size={12} />
              {t("models.actions.warmup")}
            </Button>
          </>
        ) : !runsAlone(model) ? (
          <span className="text-xs text-muted-foreground">
            {t("models.actions.partOnly")}
          </span>
        ) : (
          <>
            {page && supportsChat(model) && (
              <Button
                size="sm"
                disabled
                title={t("models.detail.tryNeedsLoad")}
              >
                <Play size={15} />
                {t("models.detail.tryPlayground")}
              </Button>
            )}
            <Reasoned
              reason={
                !online
                  ? t("models.actions.offlineReason")
                  : unsupported
                    ? unsupported
                    : broken
                      ? broken
                      : model.loading
                        ? t("models.actions.loadingReason")
                        : busy
                          ? t("models.actions.busyReason")
                          : null
              }
            >
              <Button
                variant={quiet}
                size="sm"
                disabled={
                  !online ||
                  !!busy ||
                  !!unsupported ||
                  !!broken ||
                  model.loading ||
                  checking
                }
                title={unsupported ?? fit?.text}
                onClick={() => void startLoad()}
              >
                <Play size={12} />
                {checking
                  ? t("models.fit.checking")
                  : busy?.endsWith(model.id)
                    ? t("models.actions.working")
                    : t("models.actions.load")}
              </Button>
            </Reasoned>
          </>
        )}
        {model.loaded && (
          <Reasoned
            reason={
              model.pinned
                ? t("models.actions.pinnedReason")
                : model.loading
                  ? t("models.actions.loadingReason")
                  : !online
                    ? t("models.actions.offlineReason")
                    : busy
                      ? t("models.actions.busyReason")
                      : null
            }
          >
            <Button
              variant={quiet}
              size="sm"
              disabled={!online || !!busy || model.loading || model.pinned}
              onClick={(e) => requestUnload(model, e.currentTarget)}
            >
              <Square size={12} />
              {busy?.endsWith(model.id)
                ? t("models.actions.working")
                : t("models.actions.unload")}
            </Button>
          </Reasoned>
        )}
        {page && model.loaded && (
          <Button
            variant="outline"
            size="sm"
            disabled={!online || !!busy || model.loading}
            onClick={() =>
              void perform(
                `${model.pinned ? "unpin" : "pin"}:${model.id}`,
                () => loadModel(connection, model.id, { pin: !model.pinned }),
              )
            }
          >
            {model.pinned ? <PinOff size={12} /> : <Pin size={12} />}
            {model.pinned
              ? t("models.detail.facts.unpin")
              : t("models.detail.facts.pin")}
          </Button>
        )}
        <ModelManagement
          connection={connection}
          modelId={model.id}
          disabled={!online || !!busy || model.loading}
          perform={perform}
          deletable={deletable}
          extraItems={more}
        />
      </div>
      <FitHint fit={fit} className="basis-full" />
      {dialog}
    </div>
  );
}
