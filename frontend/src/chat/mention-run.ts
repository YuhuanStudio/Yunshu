/**
 * What a message with mentions does. Where one request can do the job without the model deciding (draw, change a
 * picture, read aloud, write down, hand to an agent) it goes straight there; named tools of the model travel as the
 * request's own fields (`namedFields`). Two things that have no meaning together are said before sending.
 */
import { t } from "../i18n/index.ts";
import { randomId } from "../secure-context.ts";
import type { Attached, Mention } from "./attached.ts";
import { drawInto, type Painting } from "./picture-run.ts";
import { reasonOf } from "./draw-direct.ts";
import type { GeneratedImage } from "./generated-image.ts";

export type Act = "model" | "draw" | "edit" | "speak" | "transcribe" | "agent";

const tools = (mentions: readonly Mention[]) =>
  mentions.filter((m) => m.kind === "tool").map((m) => m.ref);

export function actOf(mentions: readonly Mention[]): Act {
  if (mentions.some((m) => m.kind === "agent")) return "agent";
  const named = tools(mentions);
  if (named.includes("image")) return "draw";
  if (named.includes("edit")) return "edit";
  if (named.includes("transcribe")) return "transcribe";
  const model = mentions.some(
    (m) => m.kind === "mcp" || ["search", "fetch", "code"].includes(m.ref),
  );
  return named.includes("speak") && !model ? "speak" : "model";
}

/** Why what was named cannot be sent as it stands; "" when it can. */
export function problemOf(
  mentions: readonly Mention[],
  {
    words,
    files,
    answered,
    heard,
  }: {
    words: string;
    files: readonly Attached[];
    /** There is an answer that could be read aloud. */
    answered: boolean;
    /** There is a sound or a video that could be written down. */
    heard: boolean;
  },
): string {
  if (!mentions.length) return "";
  const named = tools(mentions);
  const act = actOf(mentions);
  const label = (m: Mention) => m.label;
  const clash = () =>
    t("playground.mention.clash", {
      what: mentions
        .filter(
          (m) => m.kind === "tool" || m.kind === "agent" || m.kind === "mcp",
        )
        .map(label)
        .join(t("playground.fit.and")),
    });
  const model = mentions.some(
    (m) =>
      m.kind === "mcp" ||
      (m.kind === "tool" && ["search", "fetch", "code"].includes(m.ref)),
  );
  if (
    mentions.filter((m) => m.kind === "agent").length > 1 ||
    (act === "agent" && mentions.length > 1) ||
    ["image", "edit", "transcribe"].filter((x) => named.includes(x)).length >
      1 ||
    ((act === "draw" || act === "edit") && (model || named.includes("speak")))
  )
    return clash();
  if (act === "agent") {
    if (files.length) return t("playground.mention.agentNoFiles");
    if (!words) return t("playground.mention.needWords");
  }
  if (act === "model" && !words && !files.length) {
    if (mentions.some((m) => m.kind === "tool" || m.kind === "mcp"))
      return t("playground.mention.needWords");
  }
  if ((act === "draw" || act === "edit") && !words)
    return t("playground.mention.needPicture");
  if (act === "speak" && !words && !answered)
    return t("playground.mention.needWords");
  if (act === "transcribe" && !heard) return t("playground.mention.needSound");
  return "";
}

type Row = Painting<any> extends Painting<infer M> ? M : never;
interface Turn {
  env: Painting<Row>;
  messages: readonly object[];
  words: string;
  mentions: Mention[];
  files: Attached[];
  model: string;
  temperature: number;
}

/** The person's turn and an answer that is being made, in the conversation. */
function open(turn: Turn, by: string, answer: object) {
  const reply = randomId();
  turn.env.setMessages([
    ...turn.messages,
    {
      id: randomId(),
      role: "user",
      content: turn.words,
      model: turn.model,
      temperature: turn.temperature,
      at: Date.now(),
      mentions: turn.mentions,
      ...(turn.files.length ? { files: turn.files } : {}),
    },
    {
      id: reply,
      role: "assistant",
      content: "",
      model: by,
      temperature: turn.temperature,
      ...answer,
    },
  ] as Row[]);
  return reply;
}

const put = (env: Painting<Row>, reply: string, next: object) =>
  env.setMessages((rows) =>
    rows.map((m) => (m.id === reply ? { ...m, ...next } : m)),
  );

/** One request with its Stop, and its failure in the engine's words under the message. */
async function once(
  env: Painting<Row>,
  work: (signal: AbortSignal) => Promise<void>,
) {
  const c = new AbortController();
  env.controller.current = c;
  env.setLoading(true);
  env.setError("");
  try {
    await work(c.signal);
  } catch (e) {
    env.setError(
      c.signal.aborted ? t("playground.error.stopped") : reasonOf(e),
    );
  } finally {
    env.controller.current = null;
    if (env.mounted.current) env.setLoading(false);
    env.refresh();
  }
}

export async function draw(turn: Turn, painter: string) {
  const id = `ig_${randomId()}`;
  const image: GeneratedImage = {
    id,
    status: "running",
    prompt: turn.words,
    by: "retry",
  };
  const reply = open(turn, painter, { images: [image] });
  await drawInto(turn.env, reply, id, turn.words, painter);
}

/** Words as sound: the reply holds the recording. */
export async function sound(
  env: Painting<Row>,
  reply: string,
  words: string,
  speaker: string,
) {
  await once(env, async (signal) => {
    const { postBlob } = await import("../studio/studio-net.ts");
    const { speechBody, spokenText } = await import("../use-read-aloud.ts");
    const blob = await postBlob(
      env.connection,
      "/audio/speech",
      {
        json: await speechBody(env.connection, speaker, spokenText(words)),
      },
      signal,
    );
    const { readDataUrl } = await import("../playground-files.ts");
    put(env, reply, { sound: await readDataUrl(blob, "audio/wav") });
  });
}

export async function speak(turn: Turn, speaker: string, last: string) {
  const reply = open(turn, speaker, {});
  await sound(turn.env, reply, turn.words || last, speaker);
}

/** The newest sound or video written down; one already written is not written again. */
export async function writeDown(
  turn: Turn,
  media: Attached,
  speech: readonly { id: string; loaded: boolean; size_gb?: number }[],
) {
  const reply = open(turn, media.transcriber ?? speech[0]?.id ?? "", {});
  if (media.transcript)
    return put(turn.env, reply, { content: media.transcript });
  await once(turn.env, async (signal) => {
    const { transcribeAny } = await import("../transcribe-any.ts");
    const { dataBlob } = await import("./media.ts");
    const done = await transcribeAny(
      turn.env.connection,
      speech,
      dataBlob(media.url),
      media.name,
      { signal },
    );
    put(turn.env, reply, { content: done.result.text, model: done.model });
  });
}

/**
 * The words go to the agent's own session: the one already open for this project, else a new one. The reply only
 * says they were handed over; what the agent does with them is on its page.
 */
export async function toAgent(
  turn: Turn,
  agent: Mention,
  project: string | undefined,
) {
  const reply = open(turn, agent.label, {});
  await once(turn.env, async () => {
    const api = await import("../agent/api.ts");
    const c = turn.env.connection;
    const sessions = (await api.listSessions(c)).data.filter(
      (s) => s.harness === agent.ref && s.state !== "closed",
    );
    let session = sessions.find((s) => !project || s.project === project);
    const opened = !session;
    if (!session) {
      const where = project ?? (await api.listProjects(c)).projects[0]?.path;
      if (!where) throw new Error(t("playground.mention.needProject"));
      session = await api.createSession(c, {
        harness: agent.ref,
        project: where,
        auto_approve_edits: false,
      });
    }
    await api.sendMessage(c, session.id, turn.words);
    const { give } = await import("../handoff.ts");
    // the agent page takes it when it learns to; until then the link leads to the page
    give({ to: "agent", session: session.id, stay: true });
    put(turn.env, reply, {
      content: t(
        opened
          ? "playground.mention.agentOpened"
          : "playground.mention.agentSent",
        { agent: agent.label, project: session.project, link: "#/agent" },
      ),
    });
  });
}

/** The skills, notes and earlier files that were named, as documents beside the ones attached. */
export async function namedFiles(
  mentions: readonly Mention[],
  messages: readonly { id: string; files?: Attached[] }[],
  /** The words of the message: a note linked as [[name]] goes with it. */
  words = "",
): Promise<Attached[]> {
  const { readDataUrl } = await import("../playground-files.ts");
  const { noteStore } = await import("../noteStore.ts");
  const { skills } = await import("../skill-store.ts");
  const made: Attached[] = [];
  const text = async (name: string, body: string, from: string) => {
    const file = `${name.replace(/[/\\]/g, "-")}.md`;
    made.push({
      kind: "doc",
      name: file,
      url: await readDataUrl(
        new Blob([body], { type: "text/markdown" }),
        "text/markdown",
      ),
      from,
    });
  };
  if (words.includes("[[")) {
    const { noteLinks } = await import("../noteText.ts");
    const { noteByTitle } = await import("../noteStore.ts");
    const all = noteStore.get().notes;
    for (const link of noteLinks(words)) {
      const note = noteByTitle(all, link.title);
      if (note && !mentions.some((m) => m.ref === note.id))
        await text(note.title, note.body, `note:${note.id}`);
    }
  }
  for (const m of mentions) {
    if (m.kind === "skill") {
      const skill = skills.get().find((s) => s.id === m.ref);
      if (skill) await text(skill.name, skill.text, `skill:${m.ref}`);
    } else if (m.kind === "note") {
      const note = noteStore.get().notes.find((n) => n.id === m.ref);
      if (note) await text(note.title, note.body, `note:${m.ref}`);
    } else if (m.kind === "file") {
      const [row, at] = m.ref.split("/");
      const file = messages.find((x) => x.id === row)?.files?.[Number(at)];
      if (file) made.push(file);
    }
  }
  return made;
}
