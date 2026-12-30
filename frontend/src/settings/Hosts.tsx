import { useState } from "react";
import {
  Button,
  Chip,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
  EmptyState,
  Field,
  Input,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  StatusIndicator,
  Switch,
  copyToClipboard,
  toast,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import {
  ChevronDown,
  Copy,
  File,
  History,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  Shield,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { t, tr, useLocale } from "../i18n/index.ts";
import { localStore, useLocalStore } from "../local-store.ts";
import { notYet } from "../not-yet.ts";
import {
  EntityRow,
  FormDialog,
  MenuWords,
  PageTitle,
  RowMenu,
  askRemove,
  listOf,
  newId,
} from "./shared";

const LEVELS = ["read", "prod", "ask", "trust"] as const;
const LEVEL_ICON = {
  read: File,
  prod: ShieldAlert,
  ask: Shield,
  trust: ShieldCheck,
};
interface Host {
  id: string;
  name: string;
  address: string;
  access: string;
  /** The path of a key file (never the key), a jump host and a folder to start in. */
  keyFile?: string;
  jump?: string;
  dir?: string;
}
const hosts = localStore<Host[]>(
  "yunshu.console.sshHosts",
  [],
  listOf<Host>("id", "name", "address", "access"),
);

/** `host`, `user@host`, either with a port. A colon before the @ would be a password, which is never taken. */
const ADDRESS = /^([\w.-]+@)?([\w.-]+|\[[\da-fA-F:]+\])(:\d{1,5})?$/;
const IDLE = ["5", "15", "30", "60", "0"] as const;

// i18n-keys: providers.hosts.level.
const level = (id: string) => tr(`providers.hosts.level.${id}`);
// i18n-keys: providers.hosts.levelHelp.
const levelHelp = (id: string) => tr(`providers.hosts.levelHelp.${id}`);

/** The same connection as a command for a terminal. */
function sshCommand(h: Host) {
  const q = (s: string) =>
    /^[\w@%+=:,./~[\]-]+$/.test(s) ? s : `'${s.replaceAll("'", "'\\''")}'`;
  const port = /:(\d{1,5})$/.exec(h.address);
  return [
    "ssh",
    port && port[1] !== "22" ? `-p ${port[1]}` : "",
    h.keyFile ? `-i ${q(h.keyFile)}` : "",
    h.jump ? `-J ${q(h.jump)}` : "",
    q(port ? h.address.slice(0, port.index) : h.address),
  ]
    .filter(Boolean)
    .join(" ");
}

export default function Hosts() {
  useLocale();
  const list = useLocalStore(hosts);
  const [draft, setDraft] = useState<Host | null>(null);
  const put = (next: Host) =>
    hosts.set((now) =>
      now.some((x) => x.id === next.id)
        ? now.map((x) => (x.id === next.id ? next : x))
        : [...now, next],
    );
  const add = () =>
    setDraft({ id: newId(), name: "", address: "", access: "ask" });
  const edit = (next: Partial<Host>) =>
    setDraft((d) => (d ? { ...d, ...next } : d));
  const known = draft && list.some((x) => x.id === draft.id);
  const address = draft?.address.trim() ?? "";
  const bad = !!address && !ADDRESS.test(address);
  const copy = async (h: Host) => {
    if (await copyToClipboard(sshCommand(h)))
      toast.success(t("providers.hosts.copied"));
  };
  return (
    <div id="settings-hosts" className="flex flex-col gap-6">
      <PageTitle
        title={t("work.settings.hosts.title")}
        description={t("work.settings.hosts.description")}
        action={
          <Button size="sm" onClick={add}>
            <Plus size={14} />
            {t("work.settings.hosts.add")}
          </Button>
        }
      />
      <SettingsGroup>
        {list.map((h) => (
          <EntityRow
            key={h.id}
            data-testid="settings-host"
            // on a phone the buttons take their own line: beside them the address was cut to two letters
            stack
            icon={<Server />}
            name={h.name}
            line={
              <span className="flex min-w-0 flex-wrap items-center gap-x-1.5">
                <StatusIndicator status="offline" />
                <span className="shrink-0">
                  {t("work.settings.connectors.off")}
                </span>
                {[h.address, h.dir].filter(Boolean).map((x) => (
                  <span key={x} className="flex min-w-0 items-center gap-1.5">
                    <span aria-hidden="true">·</span>
                    <span className="min-w-0 break-all font-mono">{x}</span>
                  </span>
                ))}
              </span>
            }
            control={
              <span className="flex items-center gap-1.5">
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button
                      variant="ghost"
                      size="xs"
                      aria-label={`${t("providers.hosts.access")}: ${level(h.access)}`}
                      title={levelHelp(h.access)}
                    >
                      {level(h.access)}
                      <ChevronDown size={12} />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end">
                    <DropdownMenuRadioGroup
                      value={h.access}
                      onValueChange={(access) => put({ ...h, access })}
                    >
                      {LEVELS.map((id) => {
                        const Icon = LEVEL_ICON[id];
                        return (
                          <DropdownMenuRadioItem key={id} value={id}>
                            <Icon size={14} />
                            <MenuWords label={level(id)} desc={levelHelp(id)} />
                          </DropdownMenuRadioItem>
                        );
                      })}
                    </DropdownMenuRadioGroup>
                  </DropdownMenuContent>
                </DropdownMenu>
                <Button size="sm" variant="secondary" onClick={notYet}>
                  {t("work.settings.cloud.connect")}
                </Button>
                <RowMenu
                  name={h.name}
                  items={[
                    {
                      label: t("providers.edit"),
                      icon: <Pencil size={14} />,
                      onSelect: () => setDraft(h),
                    },
                    {
                      label: t("providers.hosts.test"),
                      icon: <RefreshCw size={14} />,
                      onSelect: notYet,
                    },
                    {
                      label: t("providers.hosts.log"),
                      icon: <History size={14} />,
                      onSelect: notYet,
                    },
                    {
                      label: t("providers.hosts.copy"),
                      icon: <Copy size={14} />,
                      onSelect: () => void copy(h),
                    },
                  ]}
                  onRemove={async () => {
                    if (await askRemove(h.name))
                      hosts.set((now) => now.filter((x) => x.id !== h.id));
                  }}
                />
              </span>
            }
          />
        ))}
        {!list.length && (
          <EmptyState
            icon={<Server />}
            title={t("work.settings.hosts.none")}
            description={t("work.settings.hosts.noneHelp")}
          />
        )}
      </SettingsGroup>
      <SettingsGroup>
        <SettingRow
          title={t("work.settings.hosts.found")}
          description={t("work.settings.hosts.foundHelp")}
          control={
            <Button size="sm" variant="secondary" onClick={notYet}>
              {t("work.settings.hosts.look")}
            </Button>
          }
        />
      </SettingsGroup>
      <SettingsGroup title={t("providers.hosts.all")}>
        <SettingRow
          title={t("providers.hosts.idle")}
          description={t("providers.hosts.idleHelp")}
          control={
            <Select value="15" onValueChange={notYet}>
              <SelectTrigger aria-label={t("providers.hosts.idle")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {IDLE.map((n) => (
                  <SelectItem key={n} value={n}>
                    {n === "0"
                      ? t("providers.hosts.never")
                      : t("providers.hosts.minutes", { n })}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          }
        />
        <SettingRow
          title={t("providers.hosts.lists")}
          description={t("providers.hosts.listsHelp")}
          control={
            <Button size="sm" variant="secondary" onClick={notYet}>
              {t("providers.edit")}
            </Button>
          }
        />
        <SettingRow
          title={t("providers.hosts.audit")}
          description={t("providers.hosts.auditHelp")}
          control={
            <span className="flex items-center gap-2">
              <Button size="sm" variant="secondary" onClick={notYet}>
                {t("providers.hosts.show")}
              </Button>
              <Switch
                label={t("providers.hosts.audit")}
                checked={false}
                onCheckedChange={notYet}
              />
            </span>
          }
        />
      </SettingsGroup>
      {draft && (
        <FormDialog
          wide
          title={
            known ? t("providers.hosts.edit") : t("work.settings.hosts.add")
          }
          saveLabel={known ? t("providers.save") : t("providers.add")}
          lead={
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={notYet}
            >
              {t("providers.hosts.test")}
            </Button>
          }
          onClose={() => setDraft(null)}
          onSave={() => {
            if (!address || bad) return t("providers.hosts.addressBad");
            if (!draft.name.trim()) return t("providers.hosts.needName");
            if (/PRIVATE KEY/.test(draft.keyFile ?? ""))
              return t("providers.hosts.keyIsPath");
            put({
              ...draft,
              name: draft.name.trim(),
              address,
              keyFile: draft.keyFile?.trim(),
              jump: draft.jump?.trim(),
              dir: draft.dir?.trim(),
            });
            setDraft(null);
          }}
        >
          <Field
            label={t("providers.hosts.address")}
            hint={t("providers.hosts.addressHint")}
            error={bad ? t("providers.hosts.addressBad") : undefined}
          >
            <Input
              autoFocus
              className="font-mono"
              value={draft.address}
              placeholder="user@example.com:22"
              spellCheck={false}
              autoComplete="off"
              autoCapitalize="off"
              onChange={(e) => edit({ address: e.target.value })}
            />
          </Field>
          <Field label={t("providers.name")}>
            <Input
              value={draft.name}
              maxLength={64}
              placeholder={t("providers.hosts.namePlaceholder")}
              autoComplete="off"
              onChange={(e) => edit({ name: e.target.value })}
            />
          </Field>
          {(
            [
              ["keyFile", "providers.hosts.keyFile", "~/.ssh/id_ed25519"],
              ["jump", "providers.hosts.jump", "user@jump.example.com"],
              ["dir", "providers.hosts.dir", "~/project"],
            ] as const
          ).map(([key, label, example]) => (
            <Field key={key} label={t(label)}>
              <Input
                className="font-mono"
                value={draft[key] ?? ""}
                placeholder={example}
                spellCheck={false}
                autoComplete="off"
                autoCapitalize="off"
                onChange={(e) => edit({ [key]: e.target.value })}
              />
            </Field>
          ))}
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium">
              {t("providers.hosts.access")}
            </span>
            <div
              role="group"
              aria-label={t("providers.hosts.access")}
              className="flex flex-wrap gap-1.5"
            >
              {LEVELS.map((id) => (
                <Chip
                  key={id}
                  type="button"
                  pressed={draft.access === id}
                  onClick={() => edit({ access: id })}
                >
                  {level(id)}
                </Chip>
              ))}
            </div>
            <div className="text-xs text-muted-foreground">
              {levelHelp(draft.access)}
            </div>
          </div>
        </FormDialog>
      )}
    </div>
  );
}
