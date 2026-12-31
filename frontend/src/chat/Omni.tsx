import { playerLabels } from "../copy-labels.ts";
/**
 * What the chat does with more than words: which model draws, hears or reads, sounds and videos made ready, what is
 * handed over from another page, and the notices and files that stand by the composer. Fetched after the chat's first
 * paint, so none of it is in the page's first load.
 */
import { Suspense, useEffect, useRef, useState, type ReactNode } from "react";
import { IconButton } from "@yuhuanowo/yunui";
import {
  ChatAttachment,
  ChatAttachmentList,
  ReplyNotice,
} from "@yuhuanowo/yunui/chat";
import { AudioPlayer } from "@yuhuanowo/yunui/patterns";
import { X } from "lucide-react";
import type { Connection } from "../api";
import { chatPrefs } from "../chat-prefs.ts";
import { useHandoff, type Handoff } from "../handoff.ts";
import { t, tr } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import { sayGone } from "../default-gone.ts";
import { modelFor, type Task } from "../default-models.ts";
import { serving, useModelCards } from "../model-takes.ts";
import { modelLabel, type Engine, type Model } from "../ui";
import type { Attached, Mention } from "./attached.ts";
import {
  mentionGroups,
  mentionItems,
  type Catalog,
  type MentionItem,
} from "./mentions.ts";
import { actOf, problemOf, type Act } from "./mention-run.ts";
import { listServers, type McpServer } from "../mcp-api.ts";
import { noteStore } from "../noteStore.ts";
import { skills } from "../skill-store.ts";
import { listHarnesses, type Harness } from "../agent/api.ts";
import ContinueMenu from "./ContinueMenu";
import DrawFit from "./DrawFit";
import type { GeneratedImage } from "./generated-image.ts";
import MediaCard from "./MediaCard";
import { prepareAll } from "./prepare-media.ts";
import type { Reach } from "./MediaCard.tsx";

/** Which model does what, as the engine's cards say. */
export interface Roles {
  drawer?: Model;
  editor?: Model;
  /** The chat model calls no tools, so it cannot call the picture tool. */
  noTools: boolean;
  speech: boolean;
  speechModels: { id: string; loaded: boolean; size_gb?: number }[];
  speaker?: string;
  reader: string;
  /** The picture model redraws from a source by a strength, rather than following an instruction. */
  redraws: boolean;
}

/** What the composer's "@" offers and what the chosen ones amount to. */
export interface Named {
  items: MentionItem[];
  groups: { id: string; label: string }[];
  /** Why it cannot be sent as it stands. */
  problem: string;
  act?: Act;
  /** The picture an "edit" mention would change. */
  source?: { url: string; name: string };
}

/** Words that ask for a picture to be changed rather than a new one. */
const CHANGE =
  // i18n-ignore
  /[改換换]|加上|加入|去掉|移除|變成|变成|change|edit|remove|replace|add |make (it|the)/i;

/** Nothing to see: works out the roles, readies sounds and videos, and takes what is handed to the chat. */
export function OmniWork({
  connection,
  engine,
  model,
  hears,
  heardVideo,
  files,
  setFiles,
  onRoles,
  onHandoff,
  messages,
  mentions,
  words,
  codeOff,
  onNamed,
}: {
  messages: (Row & { id: string; role: string; content: string })[];
  mentions: Mention[];
  words: string;
  codeOff: boolean;
  onNamed: (named: Named) => void;
  connection: Connection;
  engine: Engine;
  model: string;
  hears: boolean;
  /** The chat model takes a video with its sound. */
  heardVideo?: boolean;
  files: Attached[];
  setFiles: (change: (now: Attached[]) => Attached[]) => void;
  onRoles: (roles: Roles) => void;
  onHandoff: (h: Extract<Handoff, { to: "chat" }>) => void;
}) {
  const models = engine.status?.models ?? [];
  const cards = useModelCards(connection, models, engine.phase === "online");
  const lost: string[] = [];
  const pick = (task: Task) => {
    const { model, gone } = modelFor(connection.baseUrl, task, models, cards);
    if (gone) lost.push(gone);
    return model;
  };
  const draw = pick("draw");
  const editor = pick("edit");
  const reader = pick("ocr");
  // the default for transcription is the one asked first; gone, nothing stands in
  const heard = pick("transcribe")?.id;
  const speech = heard
    ? serving(models, "transcribe", cards).sort(
        (a, b) => Number(b.id === heard) - Number(a.id === heard),
      )
    : [];
  const speaker = pick("speak")?.id;
  useEffect(() => lost.forEach(sayGone), [lost.join()]);
  const roles: Roles = {
    drawer: draw,
    editor,
    noTools: cards.get(model)?.tools === false,
    speech: speech.length > 0,
    speechModels: speech.map(({ id, loaded, size_gb }) => ({
      id,
      loaded,
      size_gb,
    })),
    speaker,
    reader: reader?.id ?? "",
    redraws: !!cards.get(editor?.id ?? "")?.redraws,
  };
  const key = JSON.stringify(roles);
  useEffect(() => onRoles(roles), [key]);
  const taiwan = !!useLocalStore(chatPrefs).taiwan;
  const busy = useRef(new Set<string>());
  useEffect(() => {
    prepareAll(files, busy.current, setFiles, {
      connection,
      speech,
      hears,
      watches: heardVideo,
      taiwan,
      done: () => void engine.refresh(),
    });
  }, [files, hears, heardVideo, speech.length]);
  useHandoff("chat", onHandoff);
  const notes = useLocalStore(noteStore).notes;
  const skillList = useLocalStore(skills);
  const [servers, setServers] = useState<McpServer[]>([]);
  const [agents, setAgents] = useState<Harness[]>([]);
  // asked for when "@" is first used, typed or by its button
  const [opened, setOpened] = useState(false);
  const calling = opened || words.includes("@") || mentions.length > 0;
  useEffect(() => {
    const label = t("playground.notes.sources");
    const press = (e: Event) =>
      (e.target as Element).closest?.(`button[aria-label="${label}"]`) &&
      setOpened(true);
    document.addEventListener("click", press, true);
    return () => document.removeEventListener("click", press, true);
  }, []);
  useEffect(() => {
    if (!calling) return;
    const c = new AbortController();
    // a console without these routes, or no right to them: nothing of theirs is offered
    listServers(connection, c.signal).then(setServers, () => {});
    listHarnesses(connection, c.signal).then(
      (r) => setAgents(r?.data ?? []),
      () => {},
    );
    return () => c.abort();
  }, [connection.baseUrl, connection.token, calling]);
  const picture = lastPicture(files, messages);
  const media =
    files.some((f) => f.kind === "audio" || f.kind === "video") ||
    messages.some((m) =>
      m.files?.some((f) => f.kind === "audio" || f.kind === "video"),
    );
  const why = (k: string, on: boolean) =>
    // i18n-keys: playground.mention.why.
    on ? "" : tr(`playground.mention.why.${k}`);
  const toolUse = why("noTools", !roles.noTools);
  const catalog: Catalog = {
    tools: {
      image: why("noImageModel", !!draw),
      edit: why("noImageModel", !!editor) || why("noPicture", !!picture),
      search: toolUse,
      fetch: toolUse,
      code: toolUse || why("codeOff", !codeOff),
      speak: why("noVoice", !!roles.speaker),
      transcribe: why("noSpeech", roles.speech) || why("noSound", media),
    },
    servers: servers
      .filter((s) => s.enabled)
      .map((s) => ({
        name: s.name,
        ok: s.state === "connected" && !roles.noTools,
        tools: s.toolNames.map((x) => x.name),
      })),
    agents: agents.map((a) => ({
      id: a.harness,
      label: a.label,
      installed: a.installed,
    })),
    skills: skillList.filter((s) => s.on !== false),
    notes,
    files: messages.flatMap((m) =>
      (m.files ?? []).map((f, i) => ({ id: `${m.id}/${i}`, name: f.name })),
    ),
  };
  const act = mentions.length ? actOf(mentions) : undefined;
  const last = [...messages].reverse().find((m) => m.role === "assistant");
  const problem = problemOf(mentions, {
    words: words.trim(),
    files,
    answered: !!last?.content,
    heard: media,
  });
  const source = act === "edit" ? picture : undefined;
  const state = [
    JSON.stringify(catalog),
    act,
    problem,
    source?.url.length,
    source?.name,
  ].join("|");
  useEffect(
    () =>
      onNamed({
        items: mentionItems(catalog),
        groups: mentionGroups(),
        problem,
        act,
        source,
      }),
    [state],
  );
  return null;
}

/** The picture being changed and the sounds and videos waiting to be sent. */
export function OmniPending({
  connection,
  engine,
  files,
  setFiles,
  reach,
  editing,
  roles,
  onCancelEdit,
  source,
}: {
  /** The picture an "@edit picture" would change, shown before sending. */
  source?: { url: string; name: string };
  connection: Connection;
  engine: Engine;
  files: Attached[];
  setFiles: (change: (now: Attached[]) => Attached[]) => void;
  reach: Reach;
  editing: { url: string; name: string } | null;
  roles: Roles;
  onCancelEdit: () => void;
}) {
  return (
    <>
      {!editing && source && (
        <ChatAttachmentList label={t("playground.edit.editing")}>
          <ChatAttachment
            size="lg"
            name={source.name}
            data-testid="edit-source"
            preview={
              <img src={source.url} alt="" className="size-full object-cover" />
            }
          />
          <p className="max-w-sm self-center text-left text-xs text-muted-foreground">
            {t(
              roles.redraws
                ? "playground.edit.redraws"
                : "playground.edit.changes",
              { name: modelLabel(roles.editor?.id ?? "") },
            )}
          </p>
        </ChatAttachmentList>
      )}
      {editing && (
        <ChatAttachmentList label={t("playground.edit.editing")}>
          <ChatAttachment
            size="lg"
            name={editing.name}
            data-testid="edit-source"
            preview={
              <img
                src={editing.url}
                alt=""
                className="size-full object-cover"
              />
            }
            actions={
              <IconButton
                size="xs"
                icon={<X size={13} />}
                label={t("playground.edit.cancel")}
                onClick={onCancelEdit}
              />
            }
          />
          <p className="max-w-sm self-center text-left text-xs text-muted-foreground">
            {t(
              roles.redraws
                ? "playground.edit.redraws"
                : "playground.edit.changes",
              { name: modelLabel(roles.editor?.id ?? "") },
            )}
          </p>
        </ChatAttachmentList>
      )}
      {files.map((f, i) =>
        f.kind === "audio" || f.kind === "video" ? (
          <MediaCard
            key={`${f.name}-${i}`}
            file={f}
            reach={reach}
            connection={connection}
            engine={engine}
            onChange={(next) =>
              setFiles((cur) =>
                cur.map((x, j) => (j === i ? { ...x, ...next } : x)),
              )
            }
            onRemove={() => setFiles((cur) => cur.filter((_, j) => j !== i))}
          />
        ) : null,
      )}
    </>
  );
}

/** What has to be known before sending: room for the picture model, that the tool only draws, sound that is lost. */
export function OmniDock({
  connection,
  engine,
  painter,
  answering,
  wanted,
  offer,
  unheard,
  onBlock,
  onOff,
  onEdit,
  problem,
  words,
}: {
  problem: string;
  words: string;
  connection: Connection;
  engine: Engine;
  painter?: Model;
  answering: string;
  /** A picture is about to be asked for. */
  wanted: boolean;
  /** The picture the words may be meant to change, when the chat's tool is on. */
  offer?: { files: Attached[]; rows: Row[] };
  unheard: boolean;
  onBlock: (blocked: boolean) => void;
  onOff: () => void;
  onEdit: (url: string, name: string) => void;
}) {
  // a picture just attached, or words that ask for a change to an earlier one
  const last =
    offer && (offer.files.some((f) => f.kind === "image") || CHANGE.test(words))
      ? lastPicture(offer.files, offer.rows)
      : undefined;
  return (
    <>
      {problem && (
        <ReplyNotice
          placement="dock"
          className="mb-2"
          reason="refused"
          title={problem}
        />
      )}
      {wanted && painter && !painter.loaded && engine.phase === "online" && (
        <DrawFit
          connection={connection}
          engine={engine}
          image={painter.id}
          answering={answering}
          onBlock={onBlock}
          onOff={onOff}
        />
      )}
      {last && (
        <div data-testid="edit-offer">
          <ReplyNotice
            placement="dock"
            className="mb-2"
            reason="unavailable"
            title={t("playground.edit.toolOnly")}
            onRetry={() => onEdit(last.url, last.name)}
            labels={{ retry: t("playground.edit.this") }}
          />
        </div>
      )}
      {unheard && (
        <ReplyNotice
          placement="dock"
          className="mb-2"
          reason="unavailable"
          title={t("playground.media.unheard")}
        />
      )}
    </>
  );
}

interface Row {
  files?: Attached[];
  images?: GeneratedImage[];
}

/** The newest picture there is: one waiting to be sent, else the last drawn or given. */
function lastPicture(files: Attached[], rows: Row[]) {
  const pending = files.find((f) => f.kind === "image");
  if (pending) return pending;
  for (let i = rows.length - 1; i >= 0; i--) {
    const drawn = [...(rows[i].images ?? [])].reverse().find((x) => x.url);
    if (drawn) return { url: drawn.url!, name: `${drawn.id}.png` };
    const given = rows[i].files?.find((f) => f.kind === "image");
    if (given) return given;
  }
}

/** A sent sound or video. */
export function SentMedia(props: {
  file: Attached;
  connection: Connection;
  engine: Engine;
}) {
  return <MediaCard {...props} />;
}

/** The "continue with" of a picture the person gave. */
export function PictureMenu({
  file,
  connection,
  engine,
  onEdit,
}: {
  file: Attached;
  connection: Connection;
  engine: Engine;
  onEdit: (url: string, name: string) => void;
}): ReactNode {
  return (
    <Suspense fallback={null}>
      <ContinueMenu
        compact
        connection={connection}
        engine={engine}
        here="chat"
        onEdit={onEdit}
        subject={{ kind: "image", url: file.url, name: file.name }}
      />
    </Suspense>
  );
}

/** A reply that is sound. */
export function SentSound({ src }: { src: string }) {
  return (
    <div className="mt-1 w-full max-w-sm" data-testid="reply-sound">
      <AudioPlayer
        src={src}
        waveform
        downloadName="yunshu-speech.wav"
        labels={{
          ...playerLabels(),
          play: t("playground.media.play"),
          pause: t("playground.media.pause"),
          seek: t("playground.media.seek"),
          error: t("playground.media.playError"),
          download: t("studio.download"),
        }}
      />
    </div>
  );
}
