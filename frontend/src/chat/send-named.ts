/** A message with mentions: straight to the one route that does it, else to the model with what was named. */
import type { Attached, Mention } from "./attached.ts";
import type { Named, Roles } from "./Omni";
import { randomId } from "../secure-context.ts";
import * as run from "./mention-run.ts";
import { editPicture, type Painting } from "./picture-run.ts";

type Row = {
  id: string;
  role: "user" | "assistant";
  content: string;
  files?: Attached[];
};

export async function sendNamed({
  content,
  mentions,
  named,
  canSend,
  files,
  messages,
  roles,
  model,
  temperature,
  project,
  env,
  clear,
  start,
}: {
  content: string;
  mentions: Mention[];
  named: Named;
  canSend: boolean;
  files: Attached[];
  messages: Row[];
  roles: Roles;
  model: string;
  temperature: number;
  /** The folder of the conversation's project, for an agent. */
  project: string | undefined;
  env: Painting<any>;
  /** The composer is emptied once it is clear the message goes. */
  clear: () => void;
  /** An ordinary turn of the chat model. */
  start: (
    user: any,
    base: any[],
  ) => Promise<{ id: string; content: string } | undefined>;
}) {
  const act = run.actOf(mentions);
  if (act === "model" && !canSend) return;
  const source = named.source;
  const held = [
    ...files.filter((f) => f.url !== source?.url),
    ...(await run.namedFiles(mentions, messages, content)),
  ];
  const speaker = mentions.some((m) => m.ref === "speak")
    ? roles.speaker
    : undefined;
  clear();
  const turn = {
    env,
    messages,
    words: content,
    mentions,
    files: held,
    model,
    temperature,
  };
  if (act === "draw" && roles.drawer) await run.draw(turn, roles.drawer.id);
  else if (act === "edit" && source && roles.editor)
    await editPicture(env, {
      words: content,
      source,
      messages,
      model,
      painter: roles.editor.id,
      temperature,
      mentions,
    });
  else if (act === "speak" && speaker)
    await run.speak(
      turn,
      speaker,
      [...messages].reverse().find((m) => m.role === "assistant")?.content ??
        "",
    );
  else if (act === "transcribe") {
    const media = [...messages.flatMap((m) => m.files ?? []), ...held]
      .filter((f) => f.kind === "audio" || f.kind === "video")
      .at(-1);
    if (media) await run.writeDown(turn, media, roles.speechModels);
  } else if (act === "agent")
    await run.toAgent(
      turn,
      mentions.find((m) => m.kind === "agent")!,
      project,
    );
  else {
    const done = await start(
      {
        id: randomId(),
        role: "user",
        content,
        model,
        temperature,
        at: Date.now(),
        mentions,
        ...(held.length ? { files: held } : {}),
      },
      messages,
    );
    // "… then read it aloud"
    if (done && speaker) await run.sound(env, done.id, done.content, speaker);
  }
}
