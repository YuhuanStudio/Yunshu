import { Pressable } from "@yuhuanowo/yunui";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Button,
  confirm,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  HoverCard,
  HoverCardContent,
  HoverCardTrigger,
  IconButton,
  Badge,
  toast,
} from "@yuhuanowo/yunui";
import {
  AgentChat,
  AgentHandoff,
  type AgentChatEntry,
  type AgentChatMessage,
} from "@yuhuanowo/yunui/ai";
import {
  ChatAttachment,
  ChatAttachmentList,
  ChatHeader,
  GenerationStats,
  ReplyNotice,
} from "@yuhuanowo/yunui/chat";
import {
  AtSign,
  ChevronLeft,
  Download,
  Ellipsis,
  Eraser,
  FileText,
  ListChecks,
  ScrollText,
  Settings,
  X,
} from "lucide-react";
import {
  chatListLabels,
  composerLabels,
  foldLabels,
} from "./composer-labels.ts";
import { getLocale, t, tr } from "./i18n/index.ts";
import { number } from "./i18n/format.ts";
import { BrandMark } from "./BrandMark.tsx";
import { connectorLabels, useGroupConnectors } from "./GroupConnectors.ts";
import { GroupFace, MemberFace } from "./GroupFace.tsx";
import { greeting } from "./GroupGreeting.tsx";
import { lazyPart } from "./lazy-page";
import { insertMention, mentionsIn } from "./group-mention.ts";
import { useHandoff } from "./handoff.ts";
import {
  newId,
  updateGroup,
  type Group,
  type GroupMember,
  type GroupMessage,
  type RoomFile,
  roleLine,
  roleOf,
} from "./group-store.ts";
import { loadMcpEntries, mcpEntries } from "./mcp-lazy";
import type { McpCall } from "./mcp-entries";
import { useModelDirectory, nameOf as modelName } from "./model-directory";
import { bytesText } from "./byte-format";
import { rememberEngine } from "./group-icon-ai.ts";
import { keepFile, useRoomFiles } from "./group-files.ts";
import { useLoadCapabilities } from "./model-capabilities.ts";
import {
  classifyFile,
  DOCUMENT_ACCEPT,
  IMAGE_TYPES,
  MAX_FILES,
  readDataUrl,
} from "./playground-files.ts";
import type { Connection } from "./api.ts";
import { useEscStop } from "./use-esc-stop.ts";
import { useGroupTalk } from "./useGroupTalk.ts";
import type { Model } from "./ui";
import { saveBlob } from "./save-blob.ts";

const Markdown = lazyPart(() => import("./chat/Answer"));
const GeneratedPicture = lazyPart(() => import("./chat/GeneratedPicture"));
const Picture = lazyPart(() =>
  import("./PlaygroundDrawers").then((m) => ({ default: m.PlaygroundPicture })),
);
const plain = (text: string) => (
  <span className="whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</span>
);
/** What a member says, drawn as a reply is on the chat page. */
const said = (text: string, context: { streaming: boolean }) => (
  <Suspense fallback={plain(text)}>
    <Markdown content={text} streaming={context.streaming} />
  </Suspense>
);

const nameIn = (g: Group, id?: string) =>
  g.members.find((m) => m.id === id)?.name ?? t("groups.you");

const exportRoom = (g: Group) =>
  saveBlob(
    `${g.name}.md`,
    new Blob(
      [
        `# ${g.name}\n\n` +
          g.messages
            .map((m) =>
              m.handoff
                ? `_${t("groups.handoff", { from: nameIn(g, m.handoff.from), to: nameIn(g, m.handoff.to) })}_\n`
                : `**${nameIn(g, m.from)}** (${new Date(m.at).toLocaleString(getLocale())})\n\n${[
                    m.text,
                    ...(m.files ?? []).map(
                      (f) => `- ${f.name}${f.prompt ? `: ${f.prompt}` : ""}`,
                    ),
                  ]
                    .filter(Boolean)
                    .join("\n")}\n`,
            )
            .join("\n"),
      ],
      { type: "text/markdown" },
    ),
  );

const toolsLabels = () => ({
  summary: ({ tools }: { tools: number }) =>
    t("groups.tools.used", { count: tools }),
  running: t("groups.tools.running"),
  completed: t("groups.tools.done"),
  error: t("groups.tools.failed"),
  cancelled: t("groups.tools.stopped"),
});
const toolRows = (calls: readonly McpCall[] | undefined) =>
  calls?.length
    ? {
        tools: mcpEntries(calls).map((x) => x.entry),
        toolsLabels: toolsLabels(),
      }
    : {};
const thought = (
  content: string | undefined,
  ms: number | undefined,
  streaming: boolean,
) =>
  content
    ? {
        reasoning: {
          content,
          streaming,
          doneLabel:
            ms === undefined
              ? undefined
              : t("groups.talk.thought", { s: number(ms / 1000, 1) }),
          labels: { title: t("groups.talk.thinkTitle") },
        },
      }
    : {};

/** The engine's own figures for one answer, on the line with the member's name as the chat page has them. */
function Figures({ message }: { message: GroupMessage }) {
  const s = message.stats;
  if (!s) return null;
  const rows: [string, string | undefined][] = [
    [t("groups.stat.in"), s.promptTokens?.toLocaleString(getLocale())],
    [t("groups.stat.out"), s.tokens?.toLocaleString(getLocale())],
    [
      t("groups.stat.ttft"),
      s.ttftMs === undefined ? undefined : `${number(s.ttftMs, 0)} ms`,
    ],
    [t("groups.stat.total"), `${number(s.latencyMs, 0)} ms`],
  ];
  return (
    <GenerationStats
      variant="inline"
      tokens={s.tokens}
      promptTokens={s.promptTokens}
      ttftMs={s.ttftMs}
      latencyMs={s.latencyMs}
      // the time of a reply with tools includes theirs: no rate from it
      tokensPerSecond={message.tools ? null : undefined}
      details={rows.flatMap(([label, value]) =>
        value === undefined ? [] : [{ label, value }],
      )}
      detailsLabel={t("groups.stat.details")}
      formatNumber={number}
      labels={{
        in: t("groups.stat.in"),
        out: t("groups.stat.out"),
        ttft: t("groups.stat.ttft"),
        seconds: t("groups.stat.seconds"),
      }}
    />
  );
}

/** One group's room: header, what was said, and the box to say more, in YunUI's AgentChat. */
export function GroupRoom({
  group,
  panelOpen,
  onPanel,
  onBack,
  connection,
  models,
}: {
  group: Group;
  connection: Connection;
  models: readonly Model[];
  panelOpen: boolean;
  onPanel: () => void;
  onBack?: () => void;
}) {
  useModelDirectory();
  const [draft, setDraft] = useState("");
  const [to, setTo] = useState<string[]>([]);
  const [pending, setPending] = useState<(RoomFile & { url: string })[]>([]);
  const [viewing, setViewing] = useState<{ name: string; url: string } | null>(
    null,
  );
  useEffect(() => rememberEngine(connection), [connection]);
  useLoadCapabilities(connection, models.map((m) => m.id).join("\n"), true);
  const root = useRef<HTMLDivElement>(null);
  const { connectors, chosen } = useGroupConnectors(group, connection);
  const room = useGroupTalk(group.id, connection, models, chosen);
  const urls = useRoomFiles(
    group.messages.flatMap((m) => m.files?.map((f) => f.id) ?? []),
  );
  const count = group.messages.length;
  const live = room.live;
  useEscStop(() => !!live, room.stop);
  // the rows of tool calls are fetched when a room has some to show
  const [, drawn] = useState(false);
  const tooled =
    !!live?.tools.length || group.messages.some((m) => m.tools?.length);
  useEffect(() => {
    if (tooled) void loadMcpEntries().then(() => drawn(true));
  }, [tooled]);
  const member = (id?: string) => group.members.find((m) => m.id === id);
  // one element a member: a speaker who goes on is told by the same face
  const faces = useMemo(
    () =>
      new Map(
        group.members.map((m) => [m.id, <MemberFace key={m.id} member={m} />]),
      ),
    [group.members],
  );
  const mention = (id: string, on: boolean) =>
    setTo((now) =>
      on ? [...new Set([...now, id])] : now.filter((x) => x !== id),
    );
  /** Add the chosen files; each is checked on its own and the rest still attach. */
  async function addFiles(picked: File[]) {
    let count = pending.length;
    const problems = new Set<string>();
    for (const file of picked) {
      if (count >= MAX_FILES) {
        problems.add(t("groups.files.tooMany", { n: MAX_FILES }));
        break;
      }
      const how = classifyFile(file);
      if ("refused" in how) {
        // i18n-keys: groups.files.image, groups.files.doc
        problems.add(tr(`groups.files.${how.refused}`));
        continue;
      }
      try {
        const url = await readDataUrl(file, how.mime);
        count++;
        setPending((now) =>
          [
            ...now,
            {
              id: `file_${newId()}`,
              kind: how.kind,
              name: file.name,
              size: file.size,
              url,
            },
          ].slice(0, MAX_FILES),
        );
      } catch {
        problems.add(t("groups.files.unreadable", { name: file.name }));
      }
    }
    problems.forEach((p) => toast.error(p));
  }
  useHandoff("group", (h) => {
    if (h.group !== group.id) return false;
    if (h.text) setDraft((d) => (d.trim() ? `${d}\n${h.text}` : h.text!));
    if (h.file) void addFiles([h.file]);
  });
  const say = (text: string, attached: typeof pending = []) => {
    if (!text && !attached.length) return;
    if (room.live) room.stop();
    const named = [
      ...new Set([
        ...to.filter((id) => member(id)),
        ...mentionsIn(text, group.members),
      ]),
    ];
    const files = attached.map(({ url, ...file }) => {
      void keepFile(file.id, url);
      return file;
    });
    updateGroup(group.id, (g) => ({
      ...g,
      messages: [
        ...g.messages,
        {
          id: newId(),
          at: Date.now(),
          text,
          to: named,
          ...(files.length ? { files } : {}),
        },
      ],
    }));
    setDraft("");
    setTo([]);
    if (files.length) setPending([]);
    room.talk();
  };
  const focus = () =>
    requestAnimationFrame(() => {
      const box = root.current?.querySelector("textarea");
      box?.focus();
      box?.setSelectionRange(box.value.length, box.value.length);
    });
  const address = (names: string[]) => {
    setDraft((now) => names.reduce(insertMention, now));
    focus();
  };
  async function askClear() {
    const sure = await confirm({
      variant: "danger",
      title: t("groups.clear.title", { name: group.name }),
      message: t("groups.clear.body"),
      confirmText: t("groups.clear"),
      cancelText: t("work.cancel"),
    });
    if (!sure) return;
    room.discard();
    updateGroup(group.id, (g) => ({ ...g, messages: [] }));
  }
  const commands = [
    { id: "all", icon: <AtSign size={14} /> },
    { id: "summary", icon: <ScrollText size={14} /> },
    { id: "plan", icon: <ListChecks size={14} /> },
    ...(count ? [{ id: "export", icon: <Download size={14} /> }] : []),
    { id: "settings", icon: <Settings size={14} /> },
  ].map((c) => ({
    ...c,
    // i18n-keys: groups.command.
    label: tr(`groups.command.${c.id}`),
    description: `/${c.id}`,
  }));
  const run = (id: string) => {
    // the "/…" that opened the menu is not part of the message
    setDraft((now) => now.replace(/(^|\s)\/\S*$/, "$1"));
    if (id === "all") address(group.members.map((m) => m.name));
    else if (id === "export") exportRoom(group);
    else if (id === "settings") onPanel();
    // i18n-keys: groups.ask.
    else say(tr(`groups.ask.${id}`));
  };
  const placeholder = group.name
    ? t("groups.placeholder", { name: group.name })
    : t("work.groups.placeholder");

  const who = (m: GroupMember | undefined, model?: string) => ({
    role: "assistant" as const,
    name: m?.name ?? "?",
    avatar: m && faces.get(m.id),
    badges: (
      <>
        {m && roleOf(m) && (
          <span className="text-muted-foreground">{roleOf(m)}</span>
        )}
        {model && (
          <span className="text-muted-foreground">{modelName(model)}</span>
        )}
      </>
    ),
  });
  /** One file as YunUI's attachment: a picture is a tile that opens. */
  const attachment = (
    f: RoomFile,
    url: string | undefined,
    action?: React.ReactNode,
  ) => (
    <ChatAttachment
      key={f.id}
      name={f.name}
      data-testid={action ? "group-file-pending" : "group-file"}
      actions={action}
      {...(f.kind === "image" && url
        ? {
            size: "lg" as const,
            preview: (
              <img src={url} alt={f.name} className="size-full object-cover" />
            ),
            onOpen: () => setViewing({ name: f.name, url }),
            openLabel: t("groups.files.open", { name: f.name }),
          }
        : {
            meta: url
              ? `${t("groups.files.document")} · ${bytesText(f.size)}`
              : t("groups.files.gone"),
            icon: <FileText size={16} />,
          })}
    />
  );
  /** What a member who draws made: the picture in its reply, or its place while it is drawn. */
  const pictures = (
    files: readonly RoomFile[],
    running?: string,
  ): AgentChatMessage["parts"] =>
    (running ? [{ id: running, name: "", prompt: "" } as const] : files).map(
      (f) => ({
        id: f.id,
        type: "node" as const,
        node: (
          <Suspense fallback={null}>
            <GeneratedPicture
              image={{
                id: f.id,
                status: running ? "running" : "done",
                prompt: f.prompt,
                url: urls.get(f.id),
              }}
              stopped={false}
            />
          </Suspense>
        ),
      }),
    );
  const note = (words: string) => (
    <p
      className="m-0 text-2xs text-muted-foreground"
      data-testid="group-file-note"
    >
      {words}
    </p>
  );
  const row = (m: GroupMessage): AgentChatEntry => {
    if (m.handoff) {
      const from = member(m.handoff.from);
      const next = member(m.handoff.to);
      const words = t("groups.handoff", {
        from: from?.name ?? "?",
        to: next?.name ?? "?",
      });
      const inked = (x?: GroupMember) =>
        x && { id: x.id, color: `var(--scheme-${x.color}-600)` };
      return {
        id: m.id,
        role: "marker",
        kind: "note",
        label: (
          <span
            className="inline-flex items-center gap-1.5"
            data-testid="group-handoff"
          >
            {from && next && (
              <AgentHandoff
                size={20}
                from={inked(from)!}
                to={inked(next)!}
                label={words}
              />
            )}
            {m.text ? `${words} · ${m.text}` : words}
          </span>
        ),
      };
    }
    const names = m.to
      .filter((id) => !mentionsIn(m.text, group.members).includes(id))
      .flatMap((id) => member(id)?.name ?? []);
    if (!m.from)
      return {
        id: m.id,
        role: "user",
        content: m.text,
        timestamp: new Date(m.at),
        attachments: m.files?.length ? (
          <ChatAttachmentList label={t("groups.files.sent")} className="mb-1.5">
            {m.files.map((f) => attachment(f, urls.get(f.id)))}
          </ChatAttachmentList>
        ) : undefined,
        badges: names.length
          ? names.map((n) => <Badge key={n}>@{n}</Badge>)
          : undefined,
      };
    const speaker = who(member(m.from), m.model);
    return {
      ...speaker,
      id: m.id,
      timestamp: new Date(m.at),
      content: m.text,
      ...(m.files?.length ? { parts: pictures(m.files), emptyText: "" } : {}),
      footer: m.unseen
        ? note(t("groups.files.unseen", { name: member(m.from)?.name ?? "?" }))
        : undefined,
      badges: (
        <>
          {speaker.badges}
          <Figures message={m} />
        </>
      ),
      ...thought(m.reasoning, m.thinkMs, false),
      ...toolRows(m.tools),
      actionBar: m.text
        ? {
            copy: m.text,
            labels: {
              group: t("work.box.actions"),
              copy: t("groups.copy"),
              copied: t("groups.copied"),
              copyFailed: t("work.box.copyFailed"),
            },
          }
        : undefined,
      notice: m.cut
        ? {
            reason: m.cut,
            title: t(
              m.cut === "failed" ? "groups.talk.cut" : "groups.talk.stopped",
            ),
          }
        : undefined,
    };
  };

  const messages: AgentChatEntry[] = [];
  /** A member who goes on speaking is not named again, nor is its role. */
  const goesOn = (from: string) => {
    const above = messages.at(-1);
    return above?.role === "assistant" && above.avatar === faces.get(from);
  };
  const hello = greeting(group, faces, (n) => address([n]));
  if (hello) messages.push(hello);
  group.messages.forEach((m, i) => {
    const before = group.messages[i - 1];
    if (
      new Date(m.at).toDateString() !== new Date(before?.at ?? 0).toDateString()
    )
      messages.push({
        id: `day-${m.id}`,
        role: "marker",
        kind: "date",
        date: m.at,
      });
    const goes = !!m.from && goesOn(m.from);
    const entry = row(m);
    messages.push(
      goes && entry.role === "assistant"
        ? { ...entry, badges: <Figures message={m} /> }
        : entry,
    );
  });
  if (live) {
    const waiting = !live.text && !live.reasoning && !live.tools.length;
    const drawing = live.drawing;
    const asked = [...group.messages]
      .reverse()
      .find((m) => !m.from && !m.handoff);
    messages.push({
      ...who(member(live.from), live.model),
      id: live.id,
      content: live.text,
      streaming: true,
      ...(drawing ? { parts: pictures([], live.id), emptyText: "" } : {}),
      footer: drawing
        ? asked?.files?.length
          ? note(t("groups.draw.wordsOnly"))
          : undefined
        : live.unseen
          ? note(
              t("groups.files.unseen", {
                name: member(live.from)?.name ?? "?",
              }),
            )
          : undefined,
      ...thought(live.reasoning, live.thinkMs, !live.text),
      ...toolRows(live.tools),
      ...(waiting
        ? {
            status: {
              label: !drawing
                ? t("groups.talk.thinking")
                : drawing.total
                  ? t("groups.draw.step", {
                      step: drawing.step ?? 0,
                      total: drawing.total,
                    })
                  : t("groups.draw.running"),
              phase: drawing ? "acting" : "thinking",
              active: true,
            } satisfies AgentChatMessage["status"],
          }
        : {}),
    });
  }

  return (
    <div ref={root} className="flex min-h-0 min-w-0 flex-1 flex-col">
      <AgentChat
        data-testid="group-room"
        messages={messages}
        locale={getLocale()}
        groupSpeakers
        renderContent={said}
        jumpToLatestLabel={t("groups.jumpLatest")}
        list={{ turnNavigation: true, labels: chatListLabels() }}
        foldLabels={foldLabels()}
        header={
          <ChatHeader
            left={
              <>
                {onBack && (
                  <IconButton
                    size="sm"
                    label={t("groups.backToList")}
                    icon={<ChevronLeft size={16} />}
                    onClick={onBack}
                  />
                )}
                {(group.picture || group.icon) && (
                  <GroupFace group={group} size={32} />
                )}
                <Pressable
                  className="flex min-w-0 flex-col items-start rounded-xl text-start"
                  data-testid="group-title"
                  title={t("work.groups.settings")}
                  aria-expanded={panelOpen}
                  onClick={onPanel}
                >
                  <span className="max-w-full truncate text-sm font-medium">
                    {group.name || t("work.groups.untitled")}
                  </span>
                  <span className="max-w-full truncate text-xs font-normal text-muted-foreground">
                    {group.about ||
                      t("groups.count", { count: group.members.length })}
                  </span>
                </Pressable>
              </>
            }
            actions={
              <>
                {group.members.length > 0 && (
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <Button
                        variant={panelOpen ? "secondary" : "ghost"}
                        size="sm"
                        aria-pressed={panelOpen}
                        aria-label={t("work.groups.members")}
                        data-testid="group-faces"
                        onClick={(e) => {
                          e.preventDefault();
                          onPanel();
                        }}
                      >
                        <span className="flex items-center gap-0.5">
                          {group.members.slice(0, 4).map((m) => (
                            <MemberFace
                              key={m.id}
                              member={m}
                              size={20}
                              working={live?.from === m.id}
                            />
                          ))}
                        </span>
                        {group.members.length > 4 && (
                          <span className="text-2xs">
                            +{group.members.length - 4}
                          </span>
                        )}
                      </Button>
                    </HoverCardTrigger>
                    <HoverCardContent align="end" className="w-64">
                      <ul className="m-0 flex max-h-72 list-none flex-col gap-1 overflow-y-auto p-0">
                        {group.members.map((m) => (
                          <li
                            key={m.id}
                            className="flex min-w-0 items-center gap-2 px-1 py-0.5"
                          >
                            <MemberFace
                              member={m}
                              working={live?.from === m.id}
                            />
                            <span className="flex min-w-0 flex-col">
                              <span className="truncate text-ui font-medium">
                                {m.name}
                              </span>
                              {roleLine(m, t("groups.noRole")) && (
                                <span className="truncate text-2xs text-muted-foreground">
                                  {roleLine(m, t("groups.noRole"))}
                                </span>
                              )}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </HoverCardContent>
                  </HoverCard>
                )}
                {count > 0 && (
                  <IconButton
                    size="sm"
                    label={t("groups.export")}
                    data-testid="group-export"
                    icon={<Download size={16} />}
                    onClick={() => exportRoom(group)}
                  />
                )}
                <IconButton
                  size="sm"
                  label={t("work.groups.settings")}
                  data-testid="group-settings"
                  icon={<Settings size={16} />}
                  onClick={onPanel}
                />
              </>
            }
          />
        }
        empty={
          messages.length
            ? undefined
            : {
                icon: <BrandMark size={44} />,
                title: t("work.groups.roomTitle"),
                description: t("work.groups.roomHelp"),
              }
        }
        notices={
          room.problem && (
            <ReplyNotice
              placement="dock"
              className="mb-2"
              reason="failed"
              title={room.problem.message}
              detail={room.problem.detail}
              onRetry={room.retry}
              onDismiss={room.clear}
              labels={{
                retry: t("groups.talk.retry"),
                dismiss: t("groups.close"),
              }}
            />
          )
        }
        footnote={
          <p className="mt-2 text-xs text-muted-foreground">
            {group.answers === "all"
              ? t("groups.hintAll")
              : group.answers === "lead"
                ? t("groups.hintLead")
                : t("work.groups.hint")}
          </p>
        }
        composer={{
          loading: !!live,
          onStop: room.stop,
          sendWhileLoading: true,
          value: draft,
          onChange: setDraft,
          onSend: () => say(draft.trim(), pending),
          allowSendEmpty: pending.length > 0,
          placeholder,
          minRows: 1,
          // pictures are offered to any room: who cannot see them is told so
          attach: { accept: [...IMAGE_TYPES, DOCUMENT_ACCEPT].join(",") },
          onFiles: (files) => void addFiles(files),
          attachments: pending.length ? (
            <ChatAttachmentList label={t("groups.files.pending")}>
              {pending.map((f) =>
                attachment(
                  f,
                  f.url,
                  <IconButton
                    size="xs"
                    icon={<X size={13} />}
                    label={t("groups.files.remove", { name: f.name })}
                    onClick={() =>
                      setPending((now) => now.filter((x) => x.id !== f.id))
                    }
                  />,
                ),
              )}
            </ChatAttachmentList>
          ) : undefined,
          commandItems: commands,
          onCommandSelect: (c) => run(c.id),
          connectors,
          toolbar: (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <IconButton
                  size="sm"
                  label={t("groups.more")}
                  data-testid="group-composer-more"
                  icon={<Ellipsis size={16} />}
                />
              </DropdownMenuTrigger>
              <DropdownMenuContent side="top" align="start">
                <DropdownMenuItem onSelect={onPanel}>
                  <Settings size={14} />
                  {t("work.groups.settings")}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  className="text-error"
                  disabled={!count}
                  onSelect={() => void askClear()}
                >
                  <Eraser size={14} />
                  {t("groups.clear")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          ),
          sourceItems: group.members.map((m) => ({
            id: m.id,
            label: m.name,
            description: roleOf(m) || undefined,
            icon: <MemberFace member={m} size={20} />,
          })),
          selectedSourceIds: to,
          onSourceToggle: mention,
          labels: {
            ...composerLabels(),
            prompt: placeholder,
            sources: t("work.groups.members"),
            noSources: t("work.groups.noMembers"),
            noMatchingSources: t("groups.noMatch"),
            commands: t("groups.commands"),
            removeSource: (label) => t("groups.unmention", { name: label }),
            send: t("groups.send"),
            stop: t("groups.talk.stop"),
            attach: t("groups.attach"),
            drop: t("groups.drop"),
            ...connectorLabels(),
          },
        }}
      />
      {viewing && (
        <Suspense fallback={null}>
          <Picture picture={viewing} onClose={() => setViewing(null)} />
        </Suspense>
      )}
    </div>
  );
}
