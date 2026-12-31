import { Suspense, useEffect, useRef, useState } from "react";
import { Button, IconButton, NavTabs, StateMessage } from "@yuhuanowo/yunui";
import { SplitHandle } from "@yuhuanowo/yunui/patterns";
import {
  FileDiff,
  FileText,
  FolderOpen,
  Globe,
  Maximize2,
  Minimize2,
  PanelRightClose,
  Search,
  SquareTerminal,
} from "lucide-react";
import { BrowserPane } from "./bench/BrowserPane.tsx";
import { ChangesPane } from "./bench/ChangesPane.tsx";
import { FilePane, FilesEmpty } from "./bench/FilePane.tsx";
import { OutputPane } from "./bench/OutputPane.tsx";
import { useRoom } from "./bench/useRoom.ts";
import {
  benchStore,
  closeTab,
  newBrowser,
  openFiles,
  openKind,
  picked,
  selectTab,
  type BenchTab,
} from "./bench/store.ts";
import type { BenchChange, BenchJob } from "./bench/types.ts";
import { t, useLocale } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page";
import { useLocalStore } from "./local-store.ts";

const QuickOpen = lazyPart(() => import("./bench/QuickOpen"));

const MIN = 320,
  MAX = 720;

function name(tab: BenchTab) {
  if (tab.kind === "file") return tab.name;
  if (tab.kind !== "browser") return t(`work.bench.${tab.kind}`);
  const url = tab.history[tab.at];
  return url ? new URL(url).host : t("work.bench.browser");
}

const GLYPHS = {
  changes: FileDiff,
  output: SquareTerminal,
  files: FolderOpen,
  file: FileText,
  browser: Globe,
};
const glyph = (tab: BenchTab) => {
  const Icon = GLYPHS[tab.kind];
  return <Icon size={14} aria-hidden />;
};

/** A tab its icon alone can tell apart: not a file, not a page that is open. */
const isStanding = (x: BenchTab) =>
  x.kind !== "file" && (x.kind !== "browser" || x.at < 0);

/** The panel beside a conversation: what was changed, files, a browser and program output. */
export default function Workbench({
  onClose,
  changes = [],
  jobs = [],
}: {
  onClose: () => void;
  changes?: readonly BenchChange[];
  jobs?: readonly BenchJob[];
}) {
  useLocale();
  const state = useLocalStore(benchStore);
  const [width, setWidth] = useState(420);
  const [max, setMax] = useState(false);
  const [quick, setQuick] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const panel = useRef<HTMLElement>(null);
  const room = useRoom(panel);
  // too little room beside the conversation: the panel lies over it instead
  const over = !max && room.free < MIN;
  // a file tab left from before a reload has nothing to show
  const tabs = state.tabs.filter((x) => x.kind !== "file" || picked.has(x.id));
  const tab = tabs.find((x) => x.id === state.active) ?? tabs[0];
  const pick = () => input.current?.click();
  // too narrow for every name: a standing tab not in front shows its icon alone
  const iconOnly = (x: BenchTab) =>
    !max && width < 512 && x !== tab && isStanding(x);
  useEffect(() => {
    if (!max) return;
    const leave = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented) setMax(false);
    };
    window.addEventListener("keydown", leave);
    return () => window.removeEventListener("keydown", leave);
  }, [max]);
  return (
    <aside
      ref={panel}
      className={`shell-panel flex min-h-0 flex-col max-md:hidden ${max || over ? "fixed right-2 bottom-2 z-40" : "relative shrink-0"} ${over ? "border border-border shadow-xl" : ""}`}
      style={
        max || over
          ? {
              top: "calc(var(--bar-h, 2.75rem) + env(safe-area-inset-top))",
              ...(max
                ? { left: room.left }
                : {
                    right: room.beside + 8,
                    width: Math.min(width, room.width - room.beside - 16),
                  }),
            }
          : { width: Math.min(width, room.free) }
      }
      data-testid="workbench"
      aria-label={t("shell.top.workbench")}
    >
      {!max && !over && (
        <div className="absolute inset-y-0 -left-2 z-10">
          <SplitHandle
            className="h-full"
            value={width}
            min={MIN}
            max={MAX}
            grow={-1}
            label={t("work.bench.resize")}
            onLive={setWidth}
            onCommit={setWidth}
          />
        </div>
      )}
      <div className="flex items-center gap-1 px-2 py-2">
        <NavTabs
          className="-me-1 min-w-0 flex-1"
          ariaLabel={t("shell.top.workbench")}
          activeKey={tab?.id ?? ""}
          onChange={selectTab}
          onClose={(key) => closeTab(key)}
          closeLabel={(key) =>
            t("bench.closeTab", {
              name: name(tabs.find((x) => x.id === key) ?? tabs[0]!),
            })
          }
          tabs={tabs.map((x) => ({
            key: x.id,
            // closed from in front: a close button beside every icon does not fit
            closable: !iconOnly(x),
            label: (
              <span
                className="flex max-w-48 items-center gap-1.5"
                title={name(x)}
              >
                {glyph(x)}
                <span
                  className={`min-w-0 truncate ${iconOnly(x) ? "sr-only" : ""}`}
                >
                  {name(x)}
                </span>
              </span>
            ),
          }))}
        />
        <IconButton
          size="sm"
          label={t("bench.quick.title")}
          icon={<Search size={16} />}
          onClick={() => setQuick(true)}
        />
        <IconButton
          size="sm"
          label={t("work.bench.browserNew")}
          icon={<Globe size={16} />}
          onClick={() => newBrowser()}
        />
        <IconButton
          size="sm"
          label={t(max ? "bench.restore" : "bench.maximize")}
          pressed={max}
          icon={max ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
          onClick={() => setMax(!max)}
        />
        <IconButton
          size="sm"
          label={t("work.bench.hide")}
          icon={<PanelRightClose size={16} />}
          onClick={onClose}
        />
      </div>
      {quick && (
        <Suspense fallback={null}>
          <QuickOpen
            onClose={() => setQuick(false)}
            onAddress={(url) => ({
              id: "address",
              icon: <Globe size={16} />,
              title: t("bench.quick.go", { url }),
              onSelect: () => newBrowser(url),
            })}
            items={[
              ...tabs.map((x) => ({
                id: x.id,
                icon: glyph(x),
                title: name(x),
                words: name(x),
                onSelect: () => selectTab(x.id),
              })),
              {
                id: "pick",
                icon: <FolderOpen size={14} />,
                title: t("work.bench.filesOpen"),
                words: t("work.bench.filesOpen"),
                onSelect: pick,
              },
              ...(["changes", "output"] as const)
                .filter((kind) => !tabs.some((x) => x.kind === kind))
                .map((kind) => ({
                  id: `kind:${kind}`,
                  icon:
                    kind === "changes" ? (
                      <FileDiff size={14} />
                    ) : (
                      <SquareTerminal size={14} />
                    ),
                  title: t(`work.bench.${kind}`),
                  words: t(`work.bench.${kind}`),
                  onSelect: () => openKind(kind),
                })),
            ]}
          />
        </Suspense>
      )}
      <input
        ref={input}
        type="file"
        multiple
        hidden
        data-testid="bench-pick"
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = "";
          void openFiles(files);
        }}
      />
      {!tab ? (
        <div className="flex min-h-0 flex-1 items-center justify-center p-4">
          <StateMessage
            size="panel"
            icon={<FileText />}
            title={t("bench.noTabs")}
            action={
              <Button size="sm" variant="secondary" onClick={pick}>
                {t("work.bench.filesOpen")}
              </Button>
            }
          />
        </div>
      ) : tab.kind === "changes" ? (
        <ChangesPane changes={changes} />
      ) : tab.kind === "output" ? (
        <OutputPane jobs={jobs} />
      ) : tab.kind === "files" ? (
        <FilesEmpty onPick={pick} />
      ) : tab.kind === "browser" ? (
        <BrowserPane
          key={tab.id}
          id={tab.id}
          history={tab.history}
          at={tab.at}
        />
      ) : (
        <FilePane key={tab.id} picked={picked.get(tab.id)!} />
      )}
    </aside>
  );
}
