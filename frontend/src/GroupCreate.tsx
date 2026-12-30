import { Suspense, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  ChoiceCard,
  Field,
  IconButton,
  Input,
  ListItem,
  Steps,
} from "@yuhuanowo/yunui";
import { GroupLabel, RowList } from "@yuhuanowo/yunui/patterns";
import { ChevronRight, Crown, Plus, X } from "lucide-react";
import { lazyPart } from "./lazy-page.ts";
import { t } from "./i18n/index.ts";
import { GroupChoice } from "./GroupChoice.tsx";
import { MemberFace } from "./GroupFace.tsx";
import { folderOptions } from "./group-folders.ts";
import { useProjects } from "./project-store.ts";
import {
  freeColor,
  newId,
  removeMember,
  saveMember,
  type Group,
  type GroupMember,
  roleLine,
} from "./group-store.ts";
import type { Model } from "./ui";

const GroupMemberDialog = lazyPart(() => import("./GroupMemberDialog.tsx"));

const blank = (): Group => ({
  id: newId(),
  name: "",
  about: "",
  folder: "",
  answers: "auto",
  approval: "risky",
  keep: "needed",
  members: [],
  lead: "",
  messages: [],
  createdAt: Date.now(),
});

const emptyMember = (members: GroupMember[]): GroupMember => ({
  id: newId(),
  name: "",
  role: "",
  model: "",
  color: freeColor(members),
  notes: "",
});

/** A ready-made team, to be renamed or changed before the group is made. */
const team = (): GroupMember[] => {
  const members: GroupMember[] = [];
  for (const [name, role] of [
    [t("groups.team.lead"), t("groups.role.lead")],
    [t("groups.team.engineer"), t("groups.role.engineer")],
    [t("groups.team.reviewer"), t("groups.role.reviewer")],
  ] as const)
    members.push({ ...emptyMember(members), name, role });
  return members;
};

/** Making a group in two steps: what it is for, then who is in it. */
export function GroupCreate({
  models,
  onCancel,
  onCreate,
}: {
  models: readonly Model[];
  onCancel: () => void;
  onCreate: (group: Group) => void;
}) {
  const projects = useProjects();
  const [step, setStep] = useState(0);
  const [group, setGroup] = useState(blank);
  const [from, setFrom] = useState<"team" | "empty">("team");
  const [tried, setTried] = useState(false);
  const [editing, setEditing] = useState<GroupMember | null>(null);
  /** The members still are the ready-made ones, untouched. */
  const [ready, setReady] = useState(false);
  const set = (change: Partial<Group>) =>
    setGroup((g) => ({ ...g, ...change }));
  const change = (next: (g: Group) => Group) => {
    setReady(false);
    setGroup(next);
  };
  const next = () => {
    if (!group.name.trim()) return setTried(true);
    if (from === "team" && !group.members.length) {
      const members = team();
      set({ members, lead: members[0]!.id });
      setReady(true);
    } else if (from === "empty" && ready) {
      set({ members: [], lead: "" });
      setReady(false);
    }
    setStep(1);
  };
  const enter = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.nativeEvent.isComposing) next();
  };
  const isNew = !!editing && !group.members.some((m) => m.id === editing.id);
  return (
    <div className="min-h-0 flex-1 overflow-y-auto" data-testid="group-create">
      <div className="mx-auto flex w-full max-w-[520px] flex-col gap-5 px-4 py-8">
        <header className="flex flex-col items-start gap-1.5">
          <Steps
            orientation="horizontal"
            className="-mx-1.5 mb-2 w-[calc(100%+0.75rem)]"
            current={step}
            steps={[
              { title: t("groups.create.stepAbout") },
              { title: t("work.groups.members") },
            ]}
            labels={{
              done: t("groups.create.stepDone"),
              position: (n, all) => t("groups.create.stepAt", { n, all }),
            }}
          />
          <h1 className="m-0 text-xl font-semibold">
            {step ? t("groups.create.membersTitle") : t("work.groups.new")}
          </h1>
          <p className="m-0 text-sm text-muted-foreground">
            {step
              ? t("groups.create.membersHelp")
              : t("groups.create.aboutHelp")}
          </p>
        </header>
        {step === 0 ? (
          <>
            <Field label={t("groups.create.name")} count>
              <Input
                autoFocus
                maxLength={60}
                autoComplete="off"
                spellCheck={false}
                value={group.name}
                placeholder={t("groups.create.namePlaceholder")}
                onChange={(e) => set({ name: e.target.value })}
                onKeyDown={enter}
              />
            </Field>
            <Field
              label={t("groups.create.about")}
              optional
              labels={{ optional: t("groups.optional") }}
              count
            >
              <Input
                maxLength={140}
                autoComplete="off"
                value={group.about}
                placeholder={t("groups.create.aboutPlaceholder")}
                onChange={(e) => set({ about: e.target.value })}
                onKeyDown={enter}
              />
            </Field>
            <Field
              label={t("work.groups.folder")}
              hint={
                <>
                  {group.folder && (
                    <span className="block break-all">{group.folder}</span>
                  )}
                  {t("groups.folderHint")}
                </>
              }
            >
              <div data-testid="group-create-folder">
                <GroupChoice
                  aria-label={t("work.groups.folder")}
                  value={group.folder}
                  options={folderOptions(projects, group.folder)}
                  searchable
                  allowCustom={(text) => !!text.trim()}
                  onChange={(folder) => set({ folder })}
                  labels={{
                    search: t("groups.folderType"),
                    create: (text) => t("groups.folderUse", { path: text }),
                  }}
                />
              </div>
            </Field>
            <Field label={t("groups.create.from")}>
              <div className="grid grid-cols-2 gap-2">
                <ChoiceCard
                  selected={from === "team"}
                  title={t("groups.create.fromTeam")}
                  description={t("groups.create.fromTeamHelp")}
                  onClick={() => setFrom("team")}
                />
                <ChoiceCard
                  selected={from === "empty"}
                  title={t("groups.create.fromEmpty")}
                  description={t("groups.create.fromEmptyHelp")}
                  onClick={() => setFrom("empty")}
                />
              </div>
            </Field>
          </>
        ) : (
          <section>
            <GroupLabel
              title={t("groups.count", { count: group.members.length })}
              action={
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={() => setEditing(emptyMember(group.members))}
                >
                  <Plus size={12} />
                  {t("work.groups.addMember")}
                </Button>
              }
            />
            <RowList aria-label={t("work.groups.members")}>
              {group.members.map((m) => (
                <div key={m.id} className="flex items-center gap-1 pr-2">
                  <ListItem
                    data-lines="2"
                    className="min-w-0 flex-1"
                    title={t("groups.member.edit")}
                    onClick={() => setEditing(m)}
                  >
                    <MemberFace member={m} />
                    <span className="flex min-w-0 flex-1 flex-col">
                      <span className="flex items-center gap-1.5">
                        <span className="truncate text-ui font-medium">
                          {m.name}
                        </span>
                        {group.lead === m.id && (
                          <Badge>{t("groups.lead")}</Badge>
                        )}
                      </span>
                      {roleLine(m, t("groups.noRole")) && (
                        <span className="truncate text-2xs text-muted-foreground">
                          {roleLine(m, t("groups.noRole"))}
                        </span>
                      )}
                    </span>
                  </ListItem>
                  <IconButton
                    size="sm"
                    label={t("groups.member.makeLead", { name: m.name })}
                    icon={<Crown size={14} />}
                    disabled={group.lead === m.id}
                    onClick={() => change((g) => ({ ...g, lead: m.id }))}
                  />
                  <IconButton
                    size="sm"
                    label={t("groups.member.removeName", { name: m.name })}
                    icon={<X size={14} />}
                    onClick={() => change((g) => removeMember(g, m.id))}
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
        )}
        {tried && !group.name.trim() && (
          <Alert variant="error">{t("groups.create.nameNeeded")}</Alert>
        )}
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={step ? () => setStep(0) : onCancel}>
            {step ? t("groups.back") : t("work.cancel")}
          </Button>
          {step ? (
            <Button
              data-testid="group-save"
              disabled={!group.members.length}
              onClick={() =>
                onCreate({
                  ...group,
                  name: group.name.trim(),
                  about: group.about.trim(),
                  folder: group.folder.trim(),
                  createdAt: Date.now(),
                })
              }
            >
              {t("groups.create.done")}
            </Button>
          ) : (
            <Button data-testid="group-next" onClick={next}>
              {t("groups.create.next")}
              <ChevronRight size={14} />
            </Button>
          )}
        </div>
      </div>
      {editing && (
        <Suspense fallback={null}>
          <GroupMemberDialog
            initial={editing}
            isNew={isNew}
            isLead={group.lead === editing.id || !group.members.length}
            models={models}
            onClose={() => setEditing(null)}
            onSave={(member, lead) => {
              change((g) => saveMember(g, member, lead));
              setEditing(null);
            }}
            onRemove={
              isNew
                ? undefined
                : () => {
                    change((g) => removeMember(g, editing.id));
                    setEditing(null);
                  }
            }
          />
        </Suspense>
      )}
    </div>
  );
}
