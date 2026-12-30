import { useRef, useState, type ClipboardEvent } from "react";
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  EmptyState,
  Field,
  Input,
  Switch,
  Textarea,
  toast,
} from "@yuhuanowo/yunui";
import {
  DisclosureCard,
  SettingRow,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import {
  ChevronDown,
  FileText,
  Folder,
  FolderOpen,
  Pencil,
  Plus,
  Sparkles,
} from "lucide-react";
import { t, useLocale } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import { skills, type Skill } from "../skill-store.ts";
import { notYet } from "../not-yet.ts";
import {
  EntityRow,
  FormDialog,
  MenuWords,
  PageTitle,
  RowMenu,
  askRemove,
  newId,
} from "./shared";
import { readSkillText } from "./skill-text.ts";

export default function Skills() {
  useLocale();
  const list = useLocalStore(skills);
  const [draft, setDraft] = useState<Skill | null>(null);
  const put = (next: Skill) =>
    skills.set((now) =>
      now.some((x) => x.id === next.id)
        ? now.map((x) => (x.id === next.id ? next : x))
        : [...now, next],
    );
  const write = () =>
    setDraft({ id: newId(), name: "", about: "", text: "", on: true });
  const edit = (next: Partial<Skill>) =>
    setDraft((d) => (d ? { ...d, ...next } : d));
  const known = draft && list.some((x) => x.id === draft.id);
  const files = useRef<HTMLInputElement>(null);
  const folder = useRef<HTMLInputElement>(null);
  // a SKILL.md, or a folder that holds one: read here and copied, the file itself is not touched
  const bring = async (input: HTMLInputElement) => {
    const chosen = [...(input.files ?? [])];
    input.value = "";
    // an archive can't be opened in the browser yet
    if (chosen.some((f) => /\.(zip|skill)$/i.test(f.name))) return notYet();
    const found = chosen.filter((f) =>
      chosen.length > 1 ? f.name === "SKILL.md" : /\.md$/i.test(f.name),
    );
    const read = await Promise.all(
      found.map(async (f) => readSkillText(await f.text())),
    );
    let added = 0;
    for (const skill of read) {
      if (!skill?.name || !skill.body) continue;
      put({
        id: newId(),
        name: skill.name,
        about: skill.description,
        text: skill.body,
        on: true,
      });
      added++;
    }
    if (added) toast.success(t("providers.skills.imported", { count: added }));
    else toast.error(t("providers.skills.noneRead"));
  };
  // a whole SKILL.md pasted into any field fills all three
  const paste = (e: ClipboardEvent) => {
    const read = readSkillText(e.clipboardData.getData("text"));
    if (!read) return;
    e.preventDefault();
    edit({
      name: read.name || draft?.name || "",
      about: read.description,
      text: read.body,
    });
  };
  return (
    <div id="settings-skills" className="flex flex-col gap-6">
      <PageTitle
        title={t("work.settings.skills.title")}
        description={t("work.settings.skills.description")}
        action={
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button size="sm">
                <Plus size={14} />
                {t("work.settings.skills.add")}
                <ChevronDown size={14} />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem onSelect={write}>
                <Pencil size={14} />
                <MenuWords
                  label={t("providers.skills.write")}
                  desc={t("providers.skills.writeHelp")}
                />
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => folder.current?.click()}>
                <Folder size={14} />
                <MenuWords
                  label={t("providers.skills.fromFolder")}
                  desc={t("providers.skills.fromFolderHelp")}
                />
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => files.current?.click()}>
                <FileText size={14} />
                <MenuWords
                  label={t("providers.skills.fromFile")}
                  desc={t("providers.skills.fromFileHelp")}
                />
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        }
      />

      <input
        ref={files}
        type="file"
        hidden
        accept=".md,.skill,.zip"
        data-testid="skill-file"
        onChange={(e) => void bring(e.target)}
      />
      <input
        ref={folder}
        type="file"
        hidden
        // the folder picker: no standard attribute for it in React's types
        {...{ webkitdirectory: "" }}
        onChange={(e) => void bring(e.target)}
      />

      {list.length ? (
        <SettingsGroup title={t("providers.skills.mine")}>
          {list.map((s) => (
            <EntityRow
              key={s.id}
              data-testid="skill-row"
              icon={<Sparkles />}
              name={s.name}
              line={
                <span className="line-clamp-2" title={s.about}>
                  {s.about}
                </span>
              }
              control={
                <span className="flex items-center gap-2">
                  <RowMenu
                    name={s.name}
                    items={[
                      {
                        label: t("providers.edit"),
                        icon: <Pencil size={14} />,
                        onSelect: () => setDraft(s),
                      },
                      {
                        label: t("providers.skills.reveal"),
                        icon: <FolderOpen size={14} />,
                        onSelect: notYet,
                      },
                    ]}
                    onRemove={async () => {
                      if (await askRemove(s.name))
                        skills.set((now) => now.filter((x) => x.id !== s.id));
                    }}
                  />
                  <Switch
                    label={t("providers.skills.use", { name: s.name })}
                    checked={s.on !== false}
                    onCheckedChange={(on) => put({ ...s, on })}
                  />
                </span>
              }
            />
          ))}
        </SettingsGroup>
      ) : (
        <SettingsGroup>
          <EmptyState
            icon={<Sparkles />}
            title={t("work.settings.skills.none")}
            description={t("work.settings.skills.noneHelp")}
          />
        </SettingsGroup>
      )}

      <SettingsGroup>
        <SettingRow
          title={t("work.settings.skills.auto")}
          description={t("work.settings.skills.autoHelp")}
          control={
            <Switch
              label={t("work.settings.skills.auto")}
              checked={false}
              onCheckedChange={notYet}
            />
          }
        />
        <SettingRow
          title={t("providers.skills.others")}
          description={t("providers.skills.othersHelp")}
          control={
            <Button size="sm" variant="secondary" onClick={notYet}>
              {t("work.settings.hosts.look")}
            </Button>
          }
        />
      </SettingsGroup>

      <DisclosureCard title={t("providers.skills.roots")}>
        <ul className="m-0 flex list-none flex-col gap-1 p-0">
          {(
            [
              [t("providers.skills.rootProject"), ".yunshu/skills"],
              [t("providers.skills.rootHome"), "~/.yunshu/skills"],
            ] as const
          ).map(([scope, path]) => (
            <li key={path} className="flex items-baseline gap-3">
              <span
                className="min-w-0 flex-1 truncate font-mono text-xs"
                title={path}
              >
                {path}
              </span>
              <span className="shrink-0 text-xs text-muted-foreground">
                {scope}
              </span>
            </li>
          ))}
        </ul>
        <p className="m-0 mt-2 text-xs text-muted-foreground">
          {t("providers.skills.rootsHelp")}
        </p>
        <Button variant="secondary" size="sm" className="mt-2" onClick={notYet}>
          {t("providers.skills.openFolder")}
        </Button>
      </DisclosureCard>

      {draft && (
        <FormDialog
          wide
          title={
            known ? t("providers.skills.edit") : t("providers.skills.write")
          }
          saveLabel={known ? t("providers.save") : t("providers.skills.create")}
          footnote={t("providers.skills.note")}
          onClose={() => setDraft(null)}
          onSave={() => {
            const name = draft.name.trim();
            const about = draft.about.trim();
            if (!name) return t("providers.skills.needName");
            if (!about) return t("providers.skills.needAbout");
            if (!draft.text.trim()) return t("providers.skills.needText");
            put({ ...draft, name, about });
            setDraft(null);
          }}
        >
          <Field
            label={t("providers.name")}
            // the chat's "/" menu lists a skill by its name
            hint={
              draft.name.trim()
                ? t("providers.skills.slug", { name: draft.name.trim() })
                : undefined
            }
          >
            <Input
              autoFocus
              value={draft.name}
              maxLength={80}
              placeholder={t("providers.skills.namePlaceholder")}
              autoComplete="off"
              spellCheck={false}
              onPaste={paste}
              onChange={(e) => edit({ name: e.target.value })}
            />
          </Field>
          <Field
            label={t("providers.skills.about")}
            hint={t("providers.skills.aboutHint")}
          >
            <Textarea
              rows={2}
              value={draft.about}
              maxLength={1024}
              onPaste={paste}
              onChange={(e) => edit({ about: e.target.value })}
            />
          </Field>
          <Field label={t("providers.skills.text")}>
            <Textarea
              rows={10}
              value={draft.text}
              placeholder={t("providers.skills.textPlaceholder")}
              onPaste={paste}
              onChange={(e) => edit({ text: e.target.value })}
            />
          </Field>
        </FormDialog>
      )}
    </div>
  );
}
