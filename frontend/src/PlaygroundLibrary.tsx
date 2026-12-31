import { useState } from "react";
import type { Connection } from "./api.ts";
import StoredChats from "./StoredChats.tsx";
import {
  Alert,
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  FileDropzone,
  IconButton,
  Input,
  SegmentedTray,
  Sheet,
  StateMessage,
} from "@yuhuanowo/yunui";
import { Download, MoreHorizontal, Pencil, Trash2, Upload } from "lucide-react";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { fixed, modelLabel, number } from "./ui";
import { t, tr, useLocale } from "./i18n/index.ts";
import {
  BUILTIN_PRESETS,
  newId,
  type HistoryEntry,
  type Preset,
} from "./playground-library.ts";

// i18n-keys: playground.library.builtin.
const builtinName = (id: string) => tr(`playground.library.builtin.${id}`);
type Tab = "presets" | "server";

/**
 * Saved presets (system prompt + parameters + model + format) and the local conversation list,
 * in one sheet. All state lives in the caller; this only renders and reports choices.
 */
export function PlaygroundLibrary({
  open,
  connection,
  onClose,
  presets,
  stored,
  currentPreset,
  onApplyBuiltin,
  onApply,
  onSave,
  onDeletePreset,
  onResume,
  onRename,
  onOverwrite,
  onExport,
  onImport,
}: {
  open: boolean;
  connection: Connection;
  onClose: () => void;
  presets: readonly Preset[];
  /** false when the browser refused the last write. */
  stored: boolean;
  currentPreset: () => Omit<Preset, "id" | "name">;
  onApplyBuiltin: (id: (typeof BUILTIN_PRESETS)[number]["id"]) => void;
  onApply: (preset: Preset) => void;
  onSave: (preset: Preset) => void;
  onDeletePreset: (id: string) => void;
  onResume: (entry: HistoryEntry) => void;
  onRename: (id: string, name: string) => void;
  onOverwrite: (id: string) => void;
  onExport: () => void;
  onImport: (file: File) => void;
}) {
  useLocale();
  const [tab, setTab] = useState<Tab>("presets");
  const [name, setName] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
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
            { value: "server", label: t("playground.server.title") },
          ]}
        />
        {!stored && (
          <div role="status">
            <Alert variant="warning">
              {t("playground.library.storageFailed")}
            </Alert>
          </div>
        )}
        {tab === "presets" ? (
          <>
            <SettingsGroup>
              <div aria-label={t("playground.library.tab.presets")} role="list">
                {BUILTIN_PRESETS.map((p) => (
                  <div role="listitem" key={p.id}>
                    <SettingRow
                      stack={false}
                      title={builtinName(p.id)}
                      description={t("playground.library.builtin.summary", {
                        temperature: fixed(p.temperature, 1),
                      })}
                      control={
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => onApplyBuiltin(p.id)}
                        >
                          {t("playground.library.preset.apply")}
                        </Button>
                      }
                    />
                  </div>
                ))}
                {presets.map((p) => (
                  <div role="listitem" key={p.id} data-testid="saved-preset">
                    <SettingRow
                      stack={false}
                      title={p.name}
                      description={[
                        p.maxTokens == null
                          ? t("playground.library.preset.summaryAuto", {
                              temperature: fixed(p.temperature, 1),
                            })
                          : t("playground.library.preset.summary", {
                              temperature: fixed(p.temperature, 1),
                              tokens: number(p.maxTokens, 0),
                            }),
                        p.model && modelLabel(p.model),
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                      control={
                        <div className="flex items-center gap-1">
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => onApply(p)}
                          >
                            {t("playground.library.preset.apply")}
                          </Button>
                          <DropdownMenu>
                            <DropdownMenuTrigger asChild>
                              <IconButton
                                size="sm"
                                label={t("requests.list.moreActions")}
                                icon={<MoreHorizontal size={16} />}
                              />
                            </DropdownMenuTrigger>
                            <DropdownMenuContent align="end">
                              <DropdownMenuItem
                                onSelect={() => {
                                  setEditing(editing === p.id ? null : p.id);
                                  setEditName(p.name);
                                }}
                              >
                                <Pencil size={14} />
                                {t("playground.library.preset.edit")}
                              </DropdownMenuItem>
                              <DropdownMenuItem
                                className="text-error"
                                onSelect={() => onDeletePreset(p.id)}
                              >
                                <Trash2 size={14} />
                                {t("playground.server.delete")}
                              </DropdownMenuItem>
                            </DropdownMenuContent>
                          </DropdownMenu>
                        </div>
                      }
                    />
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
                  </div>
                ))}
              </div>
            </SettingsGroup>
            {!presets.length && (
              <StateMessage
                status="empty"
                size="line"
                title={t("playground.library.preset.empty")}
              />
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
        ) : (
          <StoredChats connection={connection} onResume={onResume} />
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
                variant="button"
                buttonProps={{ variant: "ghost", size: "sm" }}
                accept="application/json,.json"
                onFiles={(files) => files[0] && onImport(files[0])}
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
