import { Suspense, useEffect, useRef, useState } from "react";
import {
  Badge,
  Button,
  confirm,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  Input,
  ListItem,
  toast,
  type PickerOption,
} from "@yuhuanowo/yunui";
import {
  GroupLabel,
  InspectorRow,
  InspectorSection,
  RowList,
} from "@yuhuanowo/yunui/patterns";
import {
  CircleDollarSign,
  Folder,
  ImageUp,
  MessageSquare,
  Plus,
  Repeat,
  Shapes,
  ShieldCheck,
  Sparkles,
  Trash2,
  Users,
  type LucideIcon,
} from "lucide-react";
import { lazyPart } from "./lazy-page.ts";
import { t } from "./i18n/index.ts";
import { GroupFace, MemberFace } from "./GroupFace.tsx";
import { GroupModelPicker } from "./GroupModelPicker.tsx";
import { GroupChoice } from "./GroupChoice.tsx";
import { folderOptions } from "./group-folders.ts";
import { smallPicture } from "./group-picture.ts";
import { notYet } from "./not-yet.ts";
import { useProjects } from "./project-store.ts";
import {
  DEFAULT_CAP,
  KEEP_COSTS,
  KEEP_HOURS,
  SPEND_CAPS,
  freeColor,
  groupStore,
  newId,
  removeMember,
  saveMember,
  updateGroup,
  type Group,
  type GroupMember,
  roleLine,
} from "./group-store.ts";
import type { Model } from "./ui";

const GroupMemberDialog = lazyPart(() => import("./GroupMemberDialog.tsx"));
const GroupIconDialog = lazyPart(() => import("./GroupIconDialog.tsx"));

/** A name or a line, read until pressed; Enter or leaving keeps it, Escape takes it back. */
function Line({
  value,
  label,
  placeholder,
  strong,
  maxLength,
  onCommit,
}: {
  value: string;
  label: string;
  placeholder: string;
  strong?: boolean;
  maxLength: number;
  onCommit: (text: string) => void;
}) {
  const [text, setText] = useState<string | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const refocus = useRef(false);
  useEffect(() => {
    if (text === null && refocus.current) button.current?.focus();
    refocus.current = false;
  }, [text]);
  if (text === null)
    return (
      <Button
        ref={button}
        variant="ghost"
        size="sm"
        title={label}
        className={`h-auto max-w-full py-1 whitespace-normal [overflow-wrap:anywhere] ${strong ? "text-base font-semibold text-foreground" : ""}`}
        onClick={() => setText(value)}
      >
        {value || placeholder}
      </Button>
    );
  const done = (keep: boolean, focus: boolean) => {
    refocus.current = focus;
    setText(null);
    if (keep && text.trim() !== value) onCommit(text.trim());
  };
  return (
    <Input
      autoFocus
      aria-label={label}
      className="text-center"
      maxLength={maxLength}
      placeholder={placeholder}
      value={text}
      spellCheck={false}
      onFocus={(e) => e.currentTarget.select()}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => done(true, false)}
      onKeyDown={(e) => {
        if (e.nativeEvent.isComposing) return;
        if (e.key === "Enter") {
          e.preventDefault();
          done(true, true);
        }
        if (e.key === "Escape") {
          e.stopPropagation();
          done(false, true);
        }
      }}
    />
  );
}

/** The side panel: who the group is, its members, how it works. */
export function GroupRail({
  group,
  models,
  className = "p-4",
}: {
  group: Group;
  models: readonly Model[];
  className?: string;
}) {
  const [editing, setEditing] = useState<GroupMember | null>(null);
  const [picking, setPicking] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const projects = useProjects();
  const set = (change: Partial<Group>) =>
    updateGroup(group.id, (g) => ({ ...g, ...change }));
  // kept as chosen; nothing acts on these until members can do work
  const later = (change: Partial<Group>) => {
    set(change);
    notYet();
  };
  const isNew = !!editing && !group.members.some((m) => m.id === editing.id);

  async function askRemove(m: GroupMember) {
    const sure = await confirm({
      variant: "danger",
      title: t("groups.member.removeName", { name: m.name }),
      message: t("groups.member.removeBody"),
      confirmText: t("groups.member.remove"),
      cancelText: t("work.cancel"),
    });
    if (!sure) return;
    updateGroup(group.id, (g) => removeMember(g, m.id));
    setEditing(null);
  }
  async function askDelete() {
    const sure = await confirm({
      variant: "danger",
      title: t("groups.delete.title", { name: group.name }),
      message: t("groups.delete.body"),
      confirmText: t("groups.delete.confirm"),
      cancelText: t("work.cancel"),
    });
    if (sure) groupStore.set((all) => all.filter((g) => g.id !== group.id));
  }
  const choosePicture = (chosen: File | undefined) => {
    if (!chosen) return;
    smallPicture(chosen).then(
      (picture) => set({ picture, icon: undefined }),
      () => toast.error(t("groups.icon.failed")),
    );
  };
  const row = (
    Icon: LucideIcon,
    label: string,
    value: string,
    options: PickerOption[],
    pick: (value: string) => void,
    more?: {
      hint?: string;
      allowCustom?: (text: string) => boolean;
      labels?: { search?: string; create?: (text: string) => string };
    },
  ) => (
    <InspectorRow
      label={
        <span className="flex items-center gap-2">
          <Icon size={14} aria-hidden />
          {label}
        </span>
      }
    >
      <GroupChoice
        aria-label={label}
        size="sm"
        panelWidth="auto"
        align="end"
        value={value}
        options={options}
        onChange={pick}
        labels={more?.labels}
        allowCustom={more?.allowCustom}
        searchable={more?.allowCustom ? true : undefined}
        footer={
          more?.hint ? (
            <p className="m-0 max-w-64 px-1 text-2xs text-muted-foreground">
              {more.hint}
            </p>
          ) : undefined
        }
      />
    </InspectorRow>
  );
  const limit = (
    label: string,
    value: number,
    values: readonly number[],
    words: (n: number) => string,
    pick: (n: number) => void,
  ) => (
    <InspectorRow label={<span className="pl-6">{label}</span>}>
      <GroupChoice
        aria-label={label}
        size="sm"
        align="end"
        value={String(value)}
        options={values.map((n) => ({ value: String(n), label: words(n) }))}
        onChange={(v) => pick(Number(v))}
      />
    </InspectorRow>
  );
  const choice = (value: string, label: string, description: string) => ({
    value,
    label,
    description,
  });
  const cap = group.cap ?? DEFAULT_CAP;
  const money = (n: number) => (n ? `$${n}` : t("groups.cap.none"));

  return (
    <div
      className={`flex min-h-full flex-col gap-5 ${className}`}
      data-testid="group-rail"
      aria-label={t("work.groups.settings")}
    >
      <div className="flex flex-col items-center gap-2">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              className="h-auto rounded-2xl p-1"
              aria-label={t("work.groups.icon")}
              title={t("work.groups.icon")}
              data-testid="group-icon"
            >
              <GroupFace group={group} size={64} />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="center">
            <DropdownMenuItem onSelect={() => file.current?.click()}>
              <ImageUp size={14} />
              {t("groups.icon.upload")}
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={notYet}>
              <Sparkles size={14} />
              {t("groups.icon.ai")}
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => setPicking(true)}>
              <Shapes size={14} />
              {t("groups.icon.choose")}
            </DropdownMenuItem>
            {(group.picture || group.icon) && (
              <DropdownMenuItem
                onSelect={() => set({ picture: undefined, icon: undefined })}
              >
                <Users size={14} />
                {t("groups.icon.members")}
              </DropdownMenuItem>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
        <input
          ref={file}
          type="file"
          accept="image/*"
          className="sr-only"
          tabIndex={-1}
          aria-hidden
          data-testid="group-picture-input"
          onChange={(e) => {
            choosePicture(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <div className="flex min-w-0 flex-col items-center gap-2">
          <Line
            strong
            maxLength={60}
            label={t("groups.create.name")}
            value={group.name}
            placeholder={t("work.groups.untitled")}
            onCommit={(name) => name && set({ name })}
          />
          <Line
            maxLength={140}
            label={t("groups.create.about")}
            value={group.about}
            placeholder={t("work.groups.addAbout")}
            onCommit={(about) => set({ about })}
          />
          <span className="text-2xs text-muted-foreground">
            {t("groups.count", { count: group.members.length })}
          </span>
        </div>
      </div>
      <section>
        <GroupLabel
          title={t("work.groups.members")}
          action={
            <Button
              size="xs"
              variant="ghost"
              disabled={group.members.length >= 9}
              data-testid="group-add-member"
              onClick={() =>
                setEditing({
                  id: newId(),
                  name: "",
                  role: "",
                  model: "",
                  color: freeColor(group.members),
                  notes: "",
                })
              }
            >
              <Plus size={12} />
              {t("work.groups.addMember")}
            </Button>
          }
        />
        <RowList aria-label={t("work.groups.members")}>
          {group.members.map((m) => (
            <div
              key={m.id}
              className="flex flex-col gap-1.5 px-3 pt-1 pb-2.5"
              data-testid="group-member-row"
            >
              <ListItem
                data-lines="2"
                className="-mx-2 w-[calc(100%+1rem)]"
                title={t("groups.member.edit")}
                onClick={() => setEditing(m)}
              >
                <MemberFace member={m} />
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="flex items-center gap-1.5">
                    <span className="truncate text-ui font-medium">
                      {m.name}
                    </span>
                    {group.lead === m.id && <Badge>{t("groups.lead")}</Badge>}
                  </span>
                  {roleLine(m, t("groups.noRole")) && (
                    <span className="truncate text-2xs text-muted-foreground">
                      {roleLine(m, t("groups.noRole"))}
                    </span>
                  )}
                </span>
              </ListItem>
              <GroupModelPicker
                size="sm"
                label={t("groups.member.modelOf", { name: m.name })}
                models={models}
                kind={m.kind}
                value={m.model}
                onChange={(model) =>
                  updateGroup(group.id, (g) =>
                    saveMember(g, { ...m, model }, false),
                  )
                }
              />
            </div>
          ))}
          {!group.members.length && (
            <p className="px-3 py-3 text-xs text-muted-foreground">
              {t("work.groups.noMembers")}
            </p>
          )}
        </RowList>
      </section>
      <InspectorSection title={t("work.groups.rules")}>
        {row(
          Folder,
          t("work.groups.folder"),
          group.folder,
          folderOptions(projects, group.folder),
          (folder) => set({ folder }),
          {
            hint: t("groups.folderHint"),
            allowCustom: (text) => !!text.trim(),
            labels: {
              search: t("groups.folderType"),
              create: (text) => t("groups.folderUse", { path: text }),
            },
          },
        )}
        {row(
          CircleDollarSign,
          t("groups.cap"),
          String(cap),
          [...new Set([...SPEND_CAPS, cap])].map((n) => ({
            value: String(n),
            label: money(n),
          })),
          (v) => later({ cap: Number(v) }),
          {
            hint: t("groups.cap.help"),
            allowCustom: (text) => Number(text) >= 0.01,
            labels: {
              search: t("groups.cap.custom"),
              create: (text) => t("groups.cap.set", { amount: text }),
            },
          },
        )}
        {row(
          MessageSquare,
          t("work.groups.answers"),
          group.answers,
          [
            choice(
              "auto",
              t("work.groups.answersAuto"),
              t("groups.answers.autoHelp"),
            ),
            choice(
              "lead",
              t("groups.answers.lead"),
              t("groups.answers.leadHelp"),
            ),
            choice(
              "all",
              t("work.groups.answersAll"),
              t("groups.answers.allHelp"),
            ),
          ],
          (v) => set({ answers: v as Group["answers"] }),
          { hint: t("groups.answers.at") },
        )}
        {row(
          ShieldCheck,
          t("work.groups.approval"),
          group.approval,
          [
            choice(
              "always",
              t("work.groups.approvalAlways"),
              t("groups.approval.alwaysHelp"),
            ),
            choice(
              "risky",
              t("work.groups.approvalRisky"),
              t("groups.approval.riskyHelp"),
            ),
            choice(
              "auto",
              t("groups.approval.auto"),
              t("groups.approval.autoHelp"),
            ),
          ],
          (v) => later({ approval: v as Group["approval"] }),
          { hint: t("groups.approval.hint") },
        )}
        {row(
          Repeat,
          t("work.groups.keep"),
          group.keep,
          [
            choice(
              "always",
              t("groups.keep.always"),
              t("groups.keep.alwaysHelp"),
            ),
            choice(
              "needed",
              t("work.groups.keepNeeded"),
              t("groups.keep.neededHelp"),
            ),
            choice("off", t("work.groups.keepOff"), t("groups.keep.offHelp")),
          ],
          (v) => later({ keep: v as Group["keep"] }),
        )}
        {group.keep !== "off" && (
          <>
            {limit(
              t("groups.keep.cost"),
              group.keepCost ?? 10,
              KEEP_COSTS,
              money,
              (keepCost) => later({ keepCost }),
            )}
            {limit(
              t("groups.keep.time"),
              group.keepHours ?? 24,
              KEEP_HOURS,
              (n) =>
                n % 24 || n === 24
                  ? t("groups.keep.hours", { count: n })
                  : t("groups.keep.days", { count: n / 24 }),
              (keepHours) => later({ keepHours }),
            )}
          </>
        )}
        <p className="col-span-full m-0 text-2xs text-muted-foreground">
          {t("groups.rulesNote")}
        </p>
      </InspectorSection>
      <Button
        variant="ghost"
        size="sm"
        className="mt-auto self-center text-error"
        data-testid="group-delete"
        onClick={() => void askDelete()}
      >
        <Trash2 size={14} />
        {t("groups.delete.action")}
      </Button>
      {editing && (
        <Suspense fallback={null}>
          <GroupMemberDialog
            initial={editing}
            isNew={isNew}
            isLead={group.lead === editing.id || !group.members.length}
            models={models}
            onClose={() => setEditing(null)}
            onSave={(member, lead) => {
              updateGroup(group.id, (g) => saveMember(g, member, lead));
              setEditing(null);
            }}
            onRemove={isNew ? undefined : () => void askRemove(editing)}
          />
        </Suspense>
      )}
      {picking && (
        <Suspense fallback={null}>
          <GroupIconDialog
            group={group}
            onChange={set}
            onClose={() => setPicking(false)}
          />
        </Suspense>
      )}
    </div>
  );
}
