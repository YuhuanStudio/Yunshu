import { useState } from "react";
import type { Connection } from "./api.ts";
import StoredChats from "./StoredChats.tsx";
import {
  Button,
  EmptyState,
  FileDropzone,
  Input,
  SegmentedTray,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Sheet,
} from "@yuhuanowo/yunui";
import { Download, Upload } from "lucide-react";
import { LibraryRow } from "./LibraryRow.tsx";
import { fixed, number } from "./ui";
import { relative } from "./i18n/format.ts";
import { t, tr, useLocale } from "./i18n/index.ts";
import {
  BUILTIN_PRESETS,
  newId,
  searchHistory,
  type HistoryEntry,
  type Preset,
} from "./playground-library.ts";
import { searchSnippet } from "./playground-snippet.ts";

// i18n-keys: playground.library.builtin.
const builtinName = (id: string) => tr(`playground.library.builtin.${id}`);
type Tab = "presets" | "history" | "server";

/**
 * Saved presets (system prompt + parameters + model + format) and the local conversation list,
 * in one sheet. All state lives in the caller; this only renders and reports choices.
 */
export function PlaygroundLibrary({
  open,
  connection,
  onClose,
  presets,
  history,
  stored,
  currentPreset,
  onApplyBuiltin,
  onApply,
  onSave,
  onDeletePreset,
  onResume,
  onDeleteHistory,
  onClearHistory,
  onRename,
  onOverwrite,
  onBranch,
  onRenameHistory,
  onExportConversation,
  onExport,
  onImport,
}: {
  open: boolean;
  connection: Connection;
  onClose: () => void;
  presets: readonly Preset[];
  history: readonly HistoryEntry[];
  /** false when the browser refused the last write. */
  stored: boolean;
  currentPreset: () => Omit<Preset, "id" | "name">;
  onApplyBuiltin: (id: (typeof BUILTIN_PRESETS)[number]["id"]) => void;
  onApply: (preset: Preset) => void;
  onSave: (preset: Preset) => void;
  onDeletePreset: (id: string) => void;
  onResume: (entry: HistoryEntry) => void;
  onDeleteHistory: (id: string) => void;
  onClearHistory: () => void;
  onRename: (id: string, name: string) => void;
  onOverwrite: (id: string) => void;
  onBranch: (entry: HistoryEntry, keep: number) => void;
  onRenameHistory: (id: string, title: string) => void;
  onExportConversation: (entry: HistoryEntry, format: "md" | "json") => void;
  onExport: () => void;
  onImport: (file: File) => void;
}) {
  useLocale();
  const [tab, setTab] = useState<Tab>("presets");
  const [name, setName] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [branching, setBranching] = useState<string | null>(null);
  const [branchKeep, setBranchKeep] = useState("");
  const [query, setQuery] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameTitle, setRenameTitle] = useState("");
  const shown = searchHistory(history, query);
  const save = () => {
    const trimmed = name.trim();
    if (!trimmed) return;
    onSave({ ...currentPreset(), id: newId(), name: trimmed });
    setName("");
  };
  return (
    <Sheet
      open={open}
      onClose={onClose}
      title={t("playground.library.title")}
      closeLabel={t("playground.params.close")}
    >
      <div className="space-y-5" data-testid="playground-library">
        <SegmentedTray
          aria-label={t("playground.library.title")}
          value={tab}
          onChange={setTab}
          fillOnPhone
          options={[
            { value: "presets", label: t("playground.library.tab.presets") },
            { value: "history", label: t("playground.library.tab.history") },
            { value: "server", label: t("playground.server.title") },
          ]}
        />
        {!stored && (
          <p role="status" className="text-xs text-muted-foreground">
            {t("playground.library.storageFailed")}
          </p>
        )}
        {tab === "presets" ? (
          <>
            <ul
              className="[&>li:first-child]:pt-0 [&>li:last-child]:pb-0"
              aria-label={t("playground.library.tab.presets")}
            >
              {BUILTIN_PRESETS.map((p) => (
                <LibraryRow
                  key={p.id}
                  title={builtinName(p.id)}
                  meta={t("playground.library.builtin.summary", {
                    temperature: fixed(p.temperature, 1),
                  })}
                  action={t("playground.library.preset.apply")}
                  onAction={() => onApplyBuiltin(p.id)}
                />
              ))}
              {presets.map((p) => (
                <LibraryRow
                  key={p.id}
                  data-testid="saved-preset"
                  title={p.name}
                  meta={
                    p.maxTokens == null
                      ? t("playground.library.preset.summaryAuto", {
                          temperature: fixed(p.temperature, 1),
                        })
                      : t("playground.library.preset.summary", {
                          temperature: fixed(p.temperature, 1),
                          tokens: number(p.maxTokens, 0),
                        })
                  }
                  action={t("playground.library.preset.apply")}
                  onAction={() => onApply(p)}
                  menu={[
                    {
                      label: t("playground.library.preset.edit"),
                      onSelect: () => {
                        setEditing(editing === p.id ? null : p.id);
                        setEditName(p.name);
                      },
                    },
                    {
                      label: t("playground.server.delete"),
                      danger: true,
                      onSelect: () => onDeletePreset(p.id),
                    },
                  ]}
                >
                  {editing === p.id && (
                    <form
                      className="mt-2 flex flex-wrap items-center gap-2"
                      data-testid="preset-editor"
                      onSubmit={(e) => {
                        e.preventDefault();
                        if (!editName.trim()) return;
                        onRename(p.id, editName.trim());
                        setEditing(null);
                      }}
                    >
                      <Input
                        className="min-w-0 flex-1"
                        aria-label={t("playground.library.preset.rename")}
                        value={editName}
                        maxLength={80}
                        onChange={(e) => setEditName(e.target.value)}
                      />
                      <Button
                        type="submit"
                        size="sm"
                        variant="ghost"
                        disabled={
                          !editName.trim() || editName.trim() === p.name
                        }
                      >
                        {t("playground.library.preset.renameSave")}
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        onClick={() => {
                          onOverwrite(p.id);
                          setEditing(null);
                        }}
                      >
                        {t("playground.library.preset.overwrite")}
                      </Button>
                    </form>
                  )}
                </LibraryRow>
              ))}
            </ul>
            {!presets.length && (
              <p className="text-xs text-muted-foreground">
                {t("playground.library.preset.empty")}
              </p>
            )}
            <form
              className="flex items-center gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                save();
              }}
            >
              <Input
                aria-label={t("playground.library.preset.name")}
                placeholder={t("playground.library.preset.namePlaceholder")}
                value={name}
                maxLength={80}
                onChange={(e) => setName(e.target.value)}
              />
              <Button type="submit" size="sm" disabled={!name.trim()}>
                {t("playground.library.preset.save")}
              </Button>
            </form>
          </>
        ) : tab === "server" ? (
          <StoredChats connection={connection} onResume={onResume} />
        ) : (
          <>
            {history.length > 1 && (
              <Input
                type="search"
                aria-label={t("playground.library.history.search")}
                placeholder={t("playground.library.history.search")}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            )}
            {history.length && !shown.length ? (
              <p
                role="status"
                className="text-xs text-muted-foreground"
                data-testid="history-no-match"
              >
                {t("playground.library.history.noMatch")}
              </p>
            ) : history.length ? (
              <ul
                className="[&>li:first-child]:pt-0 [&>li:last-child]:pb-0"
                data-testid="history-list"
              >
                {shown.map((h) => (
                  <LibraryRow
                    key={h.id}
                    title={h.title || t("playground.library.history.untitled")}
                    meta={
                      <>
                        <Snippet
                          parts={searchSnippet(h.title, h.messages, query)}
                        />
                        {t("playground.library.history.messages", {
                          count: h.messages.length,
                        })}
                        {" · "}
                        {relative((Date.now() - h.at) / 1000)}
                      </>
                    }
                    action={t("playground.library.history.resume")}
                    onAction={() => onResume(h)}
                    menu={[
                      {
                        label: t("playground.library.history.rename"),
                        onSelect: () => {
                          setRenaming(renaming === h.id ? null : h.id);
                          setRenameTitle(h.title);
                        },
                      },
                      {
                        label: t("playground.library.history.branch"),
                        onSelect: () => {
                          setBranching(branching === h.id ? null : h.id);
                          setBranchKeep(String(h.messages.length));
                        },
                      },
                      ...(["md", "json"] as const).map((format) => ({
                        label: t("playground.library.history.export", {
                          format: format === "md" ? "Markdown" : "JSON",
                        }),
                        onSelect: () => onExportConversation(h, format),
                      })),
                      {
                        label: t("playground.server.delete"),
                        danger: true,
                        onSelect: () => onDeleteHistory(h.id),
                      },
                    ]}
                  >
                    {renaming === h.id && (
                      <form
                        className="mt-2 flex flex-wrap items-center gap-2"
                        data-testid="history-editor"
                        onSubmit={(e) => {
                          e.preventDefault();
                          if (!renameTitle.trim()) return;
                          onRenameHistory(h.id, renameTitle.trim());
                          setRenaming(null);
                        }}
                      >
                        <Input
                          className="min-w-0 flex-1"
                          aria-label={t(
                            "playground.library.history.renameField",
                          )}
                          value={renameTitle}
                          maxLength={120}
                          onChange={(e) => setRenameTitle(e.target.value)}
                        />
                        <Button
                          type="submit"
                          size="sm"
                          variant="ghost"
                          disabled={
                            !renameTitle.trim() ||
                            renameTitle.trim() === h.title
                          }
                        >
                          {t("playground.library.preset.renameSave")}
                        </Button>
                      </form>
                    )}
                    {branching === h.id && (
                      <div
                        className="mt-2 flex flex-wrap items-center gap-2"
                        data-testid="branch-editor"
                      >
                        <Select
                          value={branchKeep}
                          onValueChange={setBranchKeep}
                        >
                          <SelectTrigger
                            aria-label={t(
                              "playground.library.history.branchAt",
                              { n: "" },
                            )}
                            className="w-44"
                          >
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {h.messages.flatMap((m, i) =>
                              m.role === "assistant"
                                ? [
                                    <SelectItem key={i} value={String(i + 1)}>
                                      {t(
                                        "playground.library.history.branchAt",
                                        {
                                          n: (i + 1) / 2,
                                        },
                                      )}
                                    </SelectItem>,
                                  ]
                                : [],
                            )}
                          </SelectContent>
                        </Select>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => {
                            onBranch(h, Number(branchKeep));
                            setBranching(null);
                          }}
                        >
                          {t("playground.library.history.branchCreate")}
                        </Button>
                      </div>
                    )}
                  </LibraryRow>
                ))}
              </ul>
            ) : (
              <EmptyState
                size="inline"
                title={t("playground.library.history.empty")}
                description={t("playground.library.history.emptyNote")}
              />
            )}
            {history.length > 0 && (
              <Button
                size="sm"
                variant="ghost"
                className="-ml-3"
                onClick={onClearHistory}
              >
                {t("playground.library.history.clear")}
              </Button>
            )}
          </>
        )}
        {tab !== "server" && (
          <div className="space-y-2" data-testid="library-transfer">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant="ghost"
                className="-ml-3"
                onClick={onExport}
              >
                <Download size={13} />
                {t("playground.library.transfer.export")}
              </Button>
              <FileDropzone
                accept="application/json,.json"
                onFiles={(files) => files[0] && onImport(files[0])}
                className="btn btn-ghost btn-sm h-[34px] w-fit flex-row gap-1.5 border-0 px-3 py-0"
              >
                <Upload size={13} />
                {t("playground.library.transfer.import")}
              </FileDropzone>
            </div>
            <p className="text-xs text-muted-foreground">
              {t("playground.library.transfer.help")}
            </p>
          </div>
        )}
      </div>
    </Sheet>
  );
}

/** Where the search matched inside the conversation. */
function Snippet({ parts }: { parts: [string, string, string] | null }) {
  if (!parts) return null;
  return (
    <span
      className="block truncate text-xs text-muted-foreground"
      data-testid="history-snippet"
    >
      {parts[0]}
      <span className="font-semibold text-foreground">{parts[1]}</span>
      {parts[2]}
    </span>
  );
}
