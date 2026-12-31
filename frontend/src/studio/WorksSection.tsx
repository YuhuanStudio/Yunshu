import { playerLabels } from "../copy-labels.ts";
/** All works: every saved result of the Studio on one wall. */
import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Button,
  CopyButton,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogTitle,
  IconButton,
  SearchInput,
  SegmentedTray,
  StateMessage,
  confirm,
  formatDateTime,
} from "@yuhuanowo/yunui";
import {
  AudioPlayer,
  MediaEmptyState,
  MediaGallery,
  MediaLoadingState,
  type MediaResult,
} from "@yuhuanowo/yunui/patterns";
import {
  Download,
  FileText,
  Heart,
  Images,
  Maximize2,
  Trash2,
} from "lucide-react";
import { copyLabels } from "../copy-labels.ts";
import { getLocale, t, tr } from "../i18n/index.ts";
import { lazyPart } from "../lazy-page";
import { parseRoute } from "../route.ts";
import { saveBlob } from "../save-blob";
import { SHEET, useStudioHistory } from "./studio-parts";
import { useMinWidth } from "../ui";
import { studioHistory, type StudioEntry } from "./studio-history";

const Lightbox = lazyPart(() =>
  import("@yuhuanowo/yunui/content").then((m) => ({
    default: m.ImageLightbox,
  })),
);

const PAGE = 48;
type Show = "all" | "image" | "video" | "audio" | "text";
const GROUP: Record<StudioEntry["kind"], Show> = {
  image: "image",
  video: "video",
  speech: "audio",
  transcribe: "text",
  read: "text",
};

/** The words a record holds: a transcript, a reading. */
const wordsOf = (e: StudioEntry): string =>
  typeof e.meta.text === "string" ? e.meta.text : "";

const extension = (blob: Blob) => {
  const type = blob.type.split("/")[1]?.split(";")[0] ?? "";
  return { mpeg: "mp3", jpeg: "jpg", "x-wav": "wav" }[type] ?? (type || "bin");
};

function download(e: StudioEntry) {
  if (e.blob) saveBlob(`yunshu-${e.id}.${extension(e.blob)}`, e.blob);
  else
    saveBlob(
      `yunshu-${e.id}.txt`,
      new Blob([wordsOf(e)], { type: "text/plain;charset=utf-8" }),
    );
}

export function WorksSection() {
  const history = useStudioHistory();
  const [show, setShow] = useState<Show>("all");
  const [starred, setStarred] = useState(false);
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  /** The bar over the wall is for what is chosen. */
  const [picking, setPicking] = useState(false);
  const [viewing, setViewing] = useState<string | null>(null);
  const [reading, setReading] = useState<string | null>(null);
  const [limit, setLimit] = useState(PAGE);
  const end = useRef<HTMLDivElement | null>(null);
  // a sound's card needs a row of its own where the tiles are narrow
  const roomy = useMinWidth(1440);
  const [view, setView] = useState<"grid" | "list">();

  const saved = useMemo(
    // a video still being made, or one that failed, is not a work yet
    () => history.entries.filter((e) => e.kind !== "video" || !!e.blob),
    [history.entries],
  );
  // the sidebar asks for one work (`?open=`): it opens, and the address forgets it
  useEffect(() => {
    const ask = () => {
      const { page, sub, query: q } = parseRoute(location.hash);
      const e = saved.find((x) => x.id === q.get("open"));
      if (page !== "studio" || sub !== "works" || !e) return;
      setShow("all");
      setStarred(false);
      setQuery("");
      if (e.blob && ["image", "read", "video"].includes(e.kind))
        setViewing(e.id);
      else setReading(e.id);
      window.history.replaceState(null, "", "#/studio/works");
    };
    ask();
    addEventListener("hashchange", ask);
    return () => removeEventListener("hashchange", ask);
  }, [saved]);
  const needle = query.trim().toLowerCase();
  const found = saved.filter(
    (e) =>
      (show === "all" || GROUP[e.kind] === show) &&
      (!starred || e.meta.favorite === true) &&
      (!needle ||
        `${e.title}\n${e.model}\n${wordsOf(e)}`.toLowerCase().includes(needle)),
  );
  const shown = found.slice(0, limit);
  const more = found.length > limit;
  const byId = new Map(saved.map((e) => [e.id, e]));
  // what is filtered away or deleted is no longer selected
  const selected = picked.filter((id) => found.some((e) => e.id === id));

  useEffect(() => {
    if (!more || !end.current) return;
    const near = new IntersectionObserver(
      ([e]) => e.isIntersecting && setLimit((n) => n + PAGE),
      { rootMargin: "600px" },
    );
    near.observe(end.current);
    return () => near.disconnect();
  }, [more, limit]);

  // an address per picture, made when its tile comes near and released with the page
  const made = useRef(new Map<string, string>());
  useEffect(() => {
    const urls = made.current;
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
    };
  }, []);
  const urlOf = (id: string) => {
    let url = made.current.get(id);
    const blob = byId.get(id)?.blob;
    if (!url && blob) made.current.set(id, (url = URL.createObjectURL(blob)));
    return url ?? SHEET;
  };

  const mediaKind = (e: StudioEntry) =>
    !e.blob
      ? "image"
      : e.kind === "video"
        ? "video"
        : e.kind === "speech" || e.kind === "transcribe"
          ? "audio"
          : "image";
  const items: MediaResult[] = shown.map((e) => ({
    id: e.id,
    url: "",
    ...(!e.blob && typeof e.meta.text === "string"
      ? { kind: "text" as const, text: e.meta.text }
      : { kind: mediaKind(e) }),
    prompt: e.title,
    model: e.model,
    // i18n-keys: works.kind.
    meta: tr(`works.kind.${e.kind}`),
    favorite: e.meta.favorite === true,
    date: e.createdAt,
  }));

  const star = (e: StudioEntry, on: boolean) =>
    studioHistory().put({ ...e, meta: { ...e.meta, favorite: on } });
  const remove = async (ids: string[]) => {
    const sure = await confirm({
      variant: "danger",
      title: t("works.deleteTitle", { n: ids.length }),
      message:
        ids.length === 1 ? byId.get(ids[0])?.title : t("works.deleteBody"),
      confirmText: t("works.delete"),
      cancelText: t("works.cancel"),
    });
    if (!sure) return;
    for (const id of ids) await studioHistory().remove(id);
  };
  const chosen = () => selected.flatMap((id) => byId.get(id) ?? []);
  const allStarred = chosen().every((e) => e.meta.favorite === true);

  const pictures = shown.filter(
    (e) => e.blob && (e.kind === "image" || e.kind === "read"),
  );
  const at = pictures.findIndex((e) => e.id === viewing);
  const clip = shown.find((e) => e.id === viewing && e.kind === "video");
  const open = reading ? byId.get(reading) : undefined;

  if (!history.ready) return <MediaLoadingState message={t("works.loading")} />;
  if (!saved.length)
    return (
      <div data-testid="works">
        <MediaEmptyState
          icon={Images}
          title={t("works.emptyTitle")}
          description={t("works.empty")}
          action={
            <Button size="sm" asChild>
              <a href="#/studio/image">{t("works.start")}</a>
            </Button>
          }
        />
      </div>
    );

  return (
    <div data-testid="works">
      <div
        className="flex min-h-8 flex-wrap items-center gap-2 pb-3"
        data-testid="works-bar"
      >
        {picking || selected.length > 0 ? (
          <>
            <b
              className="min-w-0 flex-1 truncate text-ui font-semibold"
              aria-live="polite"
            >
              {t("works.selected", { n: selected.length })}
            </b>
            <Button
              size="sm"
              variant="secondary"
              onClick={() =>
                setPicked(
                  selected.length === found.length
                    ? []
                    : found.map((e) => e.id),
                )
              }
            >
              {t(
                selected.length === found.length
                  ? "works.selectNone"
                  : "works.selectAll",
              )}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!selected.length}
              onClick={() =>
                void Promise.all(chosen().map((e) => star(e, !allStarred)))
              }
            >
              <Heart className="size-4" />
              {t(
                selected.length && allStarred
                  ? "works.unfavorite"
                  : "works.favorite",
              )}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!selected.length}
              onClick={() => chosen().forEach(download)}
            >
              <Download className="size-4" />
              {t("works.download")}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              className="text-error"
              disabled={!selected.length}
              onClick={() => void remove(selected)}
            >
              <Trash2 className="size-4" />
              {t("works.delete")}
            </Button>
            <Button
              size="sm"
              onClick={() => {
                setPicked([]);
                setPicking(false);
              }}
            >
              {t("works.done")}
            </Button>
          </>
        ) : (
          <>
            <SegmentedTray
              aria-label={t("works.show")}
              value={show}
              onChange={(v) => {
                setShow(v);
                setLimit(PAGE);
              }}
              options={(
                ["all", "image", "video", "audio", "text"] as const
              ).map((value) => ({
                value,
                // i18n-keys: works.show_.
                label: tr(`works.show_.${value}`),
              }))}
            />
            <IconButton
              size="sm"
              label={t("works.onlyFavorites")}
              pressed={starred}
              icon={<Heart className={starred ? "fill-current" : undefined} />}
              onClick={() => setStarred(!starred)}
            />
            <span className="flex-1" />
            <SearchInput
              size="sm"
              className="w-56 max-w-full max-sm:w-full"
              value={query}
              placeholder={t("works.search")}
              aria-label={t("works.search")}
              clearLabel={t("works.clearSearch")}
              onChange={setQuery}
            />
            <Button
              size="sm"
              variant="secondary"
              disabled={!found.length}
              data-testid="works-pick"
              onClick={() => setPicking(true)}
            >
              {t("works.select")}
            </Button>
          </>
        )}
      </div>
      <MediaGallery
        groupByDate
        viewMode={view ?? (roomy ? "grid" : "list")}
        onViewModeChange={setView}
        items={items}
        loadSrc={(item) => urlOf(item.id)}
        // the boxes come with the select button: an audio card would show its own all the time
        {...(picking || selected.length > 0
          ? { selectedIds: selected, onSelectionChange: setPicked }
          : {})}
        onPreview={(item) => {
          const e = byId.get(item.id);
          if (!e?.blob) setReading(item.id);
          else setViewing(item.id);
        }}
        onToggleFavorite={(item) => {
          const e = byId.get(item.id);
          if (e) void star(e, !item.favorite);
        }}
        onDownload={(item) => {
          const e = byId.get(item.id);
          if (e) download(e);
        }}
        onDelete={(item) => void remove([item.id])}
        itemActions={(item, view) => {
          const e = byId.get(item.id);
          const tone = view === "grid" ? "onDark" : "default";
          if (e?.kind === "transcribe")
            return (
              <IconButton
                size="sm"
                tone={tone}
                label={t("works.readText")}
                onClick={() => setReading(e.id)}
                icon={<FileText />}
              />
            );
          return e?.kind === "video" && e.blob ? (
            <IconButton
              size="sm"
              tone={tone}
              label={t("works.view")}
              onClick={() => setViewing(e.id)}
              icon={<Maximize2 />}
            />
          ) : null;
        }}
        empty={<StateMessage size="section" title={t("works.none")} />}
        labels={{
          download: t("works.download"),
          delete: t("works.delete"),
          preview: t("works.view"),
          favorite: t("works.favorite"),
          unfavorite: t("works.unfavorite"),
          select: t("works.select"),
          selected: (n) => t("works.selected", { n }),
          clearSelection: t("works.clearSelection"),
          gridView: t("works.gridView"),
          listView: t("works.listView"),
          failed: t("works.unreadable"),
          expired: t("works.unreadable"),
          failedShort: t("works.unreadable"),
          expiredShort: t("works.unreadable"),
          processing: t("works.loading"),
          starting: t("works.loading"),
          today: t("works.today"),
          yesterday: t("works.yesterday"),
          undated: t("works.undated"),
          date: (d) =>
            d.toLocaleDateString(getLocale(), {
              year: "numeric",
              month: "long",
              day: "numeric",
            }),
        }}
      />
      {more && <div ref={end} className="h-px" />}
      {clip && (
        <Suspense fallback={null}>
          <Lightbox
            isOpen
            type="video"
            src={urlOf(clip.id)}
            alt={clip.title}
            caption={clip.title}
            onClose={() => setViewing(null)}
            download={() => download(clip)}
          />
        </Suspense>
      )}
      {at >= 0 && (
        <Suspense fallback={null}>
          <Lightbox
            isOpen
            items={pictures.map((e) => ({ src: urlOf(e.id), alt: e.title }))}
            index={at}
            onIndexChange={(i) => setViewing(pictures[i]?.id ?? null)}
            caption={
              <>
                {pictures[at].kind === "read"
                  ? wordsOf(pictures[at]).slice(0, 400)
                  : pictures[at].title}
                <span className="block text-2xs opacity-70">
                  {[
                    pictures[at].model,
                    String(pictures[at].meta.size ?? "").replace("x", " × "),
                    formatDateTime(pictures[at].createdAt, getLocale()),
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
              </>
            }
            onClose={() => setViewing(null)}
            download={() => download(pictures[at])}
            actions={
              <>
                <IconButton
                  tone="onDark"
                  label={t(
                    pictures[at].meta.favorite
                      ? "works.unfavorite"
                      : "works.favorite",
                  )}
                  aria-pressed={pictures[at].meta.favorite === true}
                  icon={
                    <Heart
                      className={
                        pictures[at].meta.favorite ? "fill-current" : undefined
                      }
                    />
                  }
                  onClick={() =>
                    void star(pictures[at], pictures[at].meta.favorite !== true)
                  }
                />
                <IconButton
                  tone="onDark"
                  label={t("works.delete")}
                  icon={<Trash2 />}
                  onClick={() => {
                    const id = pictures[at].id;
                    // the question would stand under the viewer: leave it first
                    setViewing(null);
                    void remove([id]);
                  }}
                />
              </>
            }
          />
        </Suspense>
      )}
      <Dialog open={!!open} onOpenChange={(o) => !o && setReading(null)}>
        <DialogContent aria-describedby={undefined}>
          <DialogTitle>
            <span className="block pr-6">{open?.title}</span>
          </DialogTitle>
          {open && (
            <div className="space-y-3">
              <p className="m-0 text-xs text-muted-foreground">
                {tr(`works.kind.${open.kind}`)} · {open.model} ·{" "}
                {formatDateTime(open.createdAt, getLocale())}
              </p>
              {open.blob && GROUP[open.kind] !== "image" && (
                <AudioPlayer
                  src={urlOf(open.id)}
                  title={open.title}
                  downloadName={`yunshu-${open.id}.${extension(open.blob)}`}
                  labels={{
                    ...playerLabels(),
                    play: t("studio.play"),
                    pause: t("studio.pause"),
                    seek: t("studio.speech.wave"),
                    download: t("studio.download"),
                    error: t("studio.failed"),
                  }}
                />
              )}
              {wordsOf(open) && (
                <>
                  <p className="m-0 whitespace-pre-wrap text-sm">
                    {wordsOf(open)}
                  </p>
                  <DialogFooter>
                    <CopyButton
                      value={wordsOf(open)}
                      labels={copyLabels(t("works.copy"))}
                    />
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() =>
                        saveBlob(
                          `yunshu-${open.id}.txt`,
                          new Blob([wordsOf(open)], {
                            type: "text/plain;charset=utf-8",
                          }),
                        )
                      }
                    >
                      TXT
                    </Button>
                  </DialogFooter>
                </>
              )}
            </div>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
