/** One file on a prompt, as the chat keeps it. Data URLs, so a kept conversation is whole. */
export interface Attached {
  kind: "image" | "doc" | "audio" | "video";
  name: string;
  url: string;
  /** The note or the skill it was made from: chosen again, it is taken out. */
  from?: string;
  /** The source of a picture edit: it went to the picture model, never to the chat model. */
  source?: boolean;
  /** Sound and video: the words of the sound track, as the person left them. */
  transcript?: string;
  /** The words as the speech model wrote them, when the shown ones were converted to Taiwan Traditional. */
  spoken?: string;
  transcriber?: string;
  /** Speech models that were tried first and failed. */
  skipped?: { model: string; reason: string }[];
  /** Why there is no transcript. */
  noWords?: string;
  state?: "working" | "ready";
  /** Video: still pictures taken from it, and the moments they are from. */
  frames?: string[];
  times?: number[];
  seconds?: number;
}

/** Sound and video go to the chat model as these parts. The words around them are for the model, not the person. */
export type MediaPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "video_url"; video_url: { url: string } }
  | { type: "input_audio"; input_audio: { data: string; format: string } };

export function mediaParts(
  f: Attached,
  hears: boolean,
  sees: boolean,
  /** The model takes the video itself; `heard`: with its sound. */
  watches = false,
  heard = false,
): MediaPart[] {
  const text = (t: string) => ({ type: "text" as const, text: t });
  const said = f.transcript?.trim();
  if (f.kind === "audio") {
    if (said)
      return [text(`[Recording "${f.name}", written down]\n${f.transcript}`)];
    if (hears && f.url.startsWith("data:audio/wav"))
      return [
        {
          type: "input_audio" as const,
          input_audio: {
            data: f.url.slice(f.url.indexOf(",") + 1),
            format: "wav",
          },
        },
      ];
    return [text(`[Recording "${f.name}": its sound could not be passed on]`)];
  }
  if (watches)
    return [
      { type: "video_url", video_url: { url: f.url } },
      ...(said && !heard
        ? [text(`[Sound track of "${f.name}", written down]\n${f.transcript}`)]
        : []),
    ];
  const frames = sees ? (f.frames ?? []) : [];
  return [
    text(
      [
        `[Video "${f.name}"${f.seconds ? `, ${Math.round(f.seconds)} s` : ""}.`,
        frames.length
          ? `You are given ${frames.length} still pictures from it, in order, taken at ${(f.times ?? []).map((t) => `${t.toFixed(1)}s`).join(", ")}; you cannot see what happens between them.`
          : "Its pictures are not included.",
        said
          ? `Its sound track, written down:\n${f.transcript}`
          : "Its sound is not included.",
        "]",
      ].join(" "),
    ),
    ...frames.map((url) => ({
      type: "image_url" as const,
      image_url: { url },
    })),
  ];
}

/** Something the person named with "@": it travels as fields of the request, never as words of the prompt. */
export interface Mention {
  /** The picker's id: `kind:ref`, then the other names it is found by. */
  id: string;
  kind: "tool" | "mcp" | "skill" | "note" | "file" | "agent";
  /** The tool, the server, the note, the agent. */
  ref: string;
  label: string;
  /** One tool of a server. */
  tool?: string;
  /** Where it stands in the words of the message; absent on a conversation kept before it did. */
  at?: number;
}

/** The request fields for what was named, for this message only; undefined when no tool was named. */
export function namedFields(mentions: readonly Mention[] | undefined) {
  const named = (mentions ?? []).filter(
    (m) =>
      m.kind === "mcp" ||
      (m.kind === "tool" && ["search", "fetch", "code"].includes(m.ref)),
  );
  if (!named.length) return;
  const has = (ref: string) =>
    named.some((m) => m.kind === "tool" && m.ref === ref);
  const servers = named.filter((m) => m.kind === "mcp");
  const only = named.length === 1 && named[0].kind === "tool";
  return {
    webSearch: has("search"),
    webFetch: has("fetch"),
    codeInterpreter: has("code"),
    mcp: [...new Set(servers.map((m) => m.ref))],
    mcpTools: Object.fromEntries(
      servers
        .filter((m) => m.tool)
        .map((m) => [
          m.ref,
          servers.filter((x) => x.ref === m.ref && x.tool).map((x) => x.tool!),
        ]),
    ),
    // one tool is named outright; several must be used, without saying which first
    toolChoice: !only
      ? "required"
      : has("search")
        ? { type: "web_search" }
        : has("code")
          ? { type: "code_interpreter" }
          : { type: "tool", name: "web_fetch" },
    /** The format that carries the choice. */
    wire: has("fetch") ? ("messages" as const) : ("responses" as const),
  };
}
