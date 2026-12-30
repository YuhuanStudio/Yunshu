import { useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Field,
  Input,
  PaletteSwatches,
  Segmented,
  Textarea,
} from "@yuhuanowo/yunui";
import { Trash2 } from "lucide-react";
import { t, tr } from "./i18n/index.ts";
import { MemberFace } from "./GroupFace.tsx";
import { GroupModelPicker } from "./GroupModelPicker.tsx";
import { MEMBER_COLORS, type GroupMember } from "./group-store.ts";
import type { Model } from "./ui";

/** Role starters: one press fills in the rest. */
const STARTERS = [
  { id: "engineer", kind: "chat", permission: "writer" },
  { id: "reviewer", kind: "chat", permission: "reviewer" },
  { id: "researcher", kind: "chat", permission: "reviewer" },
  { id: "artist", kind: "image", permission: "writer" },
] as const;

/** Add or edit one member. */
export default function GroupMemberDialog({
  initial,
  isNew,
  isLead,
  models,
  onSave,
  onRemove,
  onClose,
}: {
  initial: GroupMember;
  isNew: boolean;
  /** Leading is handed over by choosing another lead, so the current one cannot be unticked. */
  isLead: boolean;
  models: readonly Model[];
  onSave: (member: GroupMember, lead: boolean) => void;
  onRemove?: () => void;
  onClose: () => void;
}) {
  const [member, setMember] = useState(initial);
  const [lead, setLead] = useState(isLead);
  const [tried, setTried] = useState(false);
  const set = (change: Partial<GroupMember>) =>
    setMember((m) => ({ ...m, ...change }));
  const save = () => {
    if (!member.name.trim()) return setTried(true);
    onSave(
      { ...member, name: member.name.trim(), role: member.role.trim() },
      lead,
    );
  };
  const chat = member.kind !== "image";
  const enter = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.nativeEvent.isComposing) save();
  };
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("groups.close")}
        data-testid="group-member-dialog"
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save();
        }}
      >
        <DialogHeader>
          <DialogTitle>
            {isNew ? t("work.groups.addMember") : t("groups.member.edit")}
          </DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-4">
          <div className="flex items-start gap-3">
            <MemberFace member={member} size={44} />
            <div className="flex min-w-0 flex-1 flex-col gap-2">
              <Field label={t("groups.member.name")} count>
                <Input
                  autoFocus
                  data-testid="group-member-name"
                  maxLength={40}
                  autoComplete="off"
                  spellCheck={false}
                  value={member.name}
                  placeholder={t("groups.member.namePlaceholder")}
                  onChange={(e) => set({ name: e.target.value })}
                  onKeyDown={enter}
                />
              </Field>
              <PaletteSwatches
                label={t("groups.member.color")}
                size="sm"
                palettes={MEMBER_COLORS}
                value={member.color}
                onChange={(color) => set({ color })}
              />
            </div>
          </div>
          {isNew && !isLead && (
            <Field
              label={t("groups.member.starter")}
              optional
              labels={{ optional: t("groups.optional") }}
            >
              <div className="flex flex-wrap gap-1.5">
                {STARTERS.map(({ id, kind, permission }) => {
                  // i18n-keys: groups.role.
                  const role = tr(`groups.role.${id}`);
                  return (
                    <Button
                      key={id}
                      size="sm"
                      variant={member.role === role ? "secondary" : "outline"}
                      aria-pressed={member.role === role}
                      data-testid={`group-role-${id}`}
                      onClick={() =>
                        set({
                          name: role,
                          role,
                          kind,
                          permission,
                          // i18n-keys: groups.starter.
                          notes: tr(`groups.starter.${id}`),
                          model: kind === member.kind ? member.model : "",
                        })
                      }
                    >
                      {role}
                    </Button>
                  );
                })}
              </div>
            </Field>
          )}
          <Field
            label={t("groups.member.role")}
            hint={chat ? t("groups.member.roleHelp") : undefined}
            count
          >
            <Input
              maxLength={60}
              autoComplete="off"
              spellCheck={false}
              value={member.role}
              placeholder={t("groups.member.rolePlaceholder")}
              onChange={(e) => set({ role: e.target.value })}
              onKeyDown={enter}
            />
          </Field>
          <Field label={t("groups.member.model")}>
            <div className="flex flex-wrap items-center gap-2">
              <Segmented
                aria-label={t("groups.member.kind")}
                value={member.kind ?? "chat"}
                options={[
                  { value: "chat", label: t("groups.member.kind.chat") },
                  { value: "image", label: t("groups.member.kind.image") },
                ]}
                onChange={(kind) =>
                  set({ kind: kind as "chat" | "image", model: "" })
                }
              />
              <div className="min-w-40 flex-1">
                <GroupModelPicker
                  label={t("groups.member.model")}
                  models={models}
                  kind={member.kind}
                  value={member.model}
                  onChange={(model) => set({ model })}
                />
              </div>
            </div>
          </Field>
          {chat && (
            <Field
              label={t("groups.member.work")}
              hint={
                member.permission === "writer"
                  ? t("groups.member.writerHelp")
                  : t("groups.member.readerHelp")
              }
            >
              <Segmented
                aria-label={t("groups.member.work")}
                value={member.permission ?? "reviewer"}
                options={[
                  { value: "writer", label: t("groups.member.writer") },
                  { value: "reviewer", label: t("groups.member.reader") },
                ]}
                onChange={(permission) =>
                  set({ permission: permission as "writer" | "reviewer" })
                }
              />
            </Field>
          )}
          <Field
            label={t("groups.member.notes")}
            optional
            labels={{ optional: t("groups.optional") }}
          >
            <Textarea
              rows={3}
              value={member.notes}
              placeholder={t("groups.member.notesPlaceholder")}
              onChange={(e) => set({ notes: e.target.value })}
            />
          </Field>
          {isLead ? (
            <Alert variant="neutral">{t("groups.member.leadKept")}</Alert>
          ) : (
            <label className="flex cursor-pointer items-start gap-2">
              <Checkbox
                checked={lead}
                onCheckedChange={(v) => setLead(v === true)}
              />
              <span className="flex flex-col">
                <span className="text-ui font-medium">
                  {t("groups.member.lead")}
                </span>
                <span className="text-xs text-muted-foreground">
                  {t("groups.member.leadHelp")}
                </span>
              </span>
            </label>
          )}
          {tried && !member.name.trim() && (
            <Alert variant="error">{t("groups.member.nameNeeded")}</Alert>
          )}
        </div>
        <DialogFooter>
          {onRemove ? (
            <Button
              variant="destructive"
              size="sm"
              className="mr-auto"
              onClick={onRemove}
            >
              <Trash2 size={14} />
              {t("groups.member.remove")}
            </Button>
          ) : null}
          <Button variant="ghost" size="sm" onClick={onClose}>
            {t("work.cancel")}
          </Button>
          <Button size="sm" data-testid="group-member-save" onClick={save}>
            {isNew ? t("groups.member.add") : t("groups.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
