import { useEffect, useRef, useState } from "react";
import { toast } from "@yuhuanowo/yunui";
import type { Connection } from "./api";

/** The words of a reply without its marks: code blocks are left out, links keep their text. */
export const spokenText = (markdown: string) =>
  markdown
    .replace(/```[\s\S]*?(```|$)/g, " ")
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/^\s{0,3}(#{1,6}|>|[-*+]|\d+\.)\s+/gm, "")
    .replace(/[*_`~|]/g, "")
    .replace(/\s*\n\s*/g, "\n")
    .trim();

/** One reply read aloud at a time, by the engine's own speech model. */
export function useReadAloud(connection: Connection) {
  const [id, setId] = useState<string | null>(null);
  const stop = useRef<(() => void) | null>(null);
  useEffect(() => () => stop.current?.(), []);
  async function toggle(message: string, text: string, model: string) {
    const same = id === message;
    stop.current?.();
    if (same) return;
    const words = spokenText(text);
    if (!words) return;
    const ctl = new AbortController();
    const audio = new Audio();
    let url = "";
    const end = () => {
      ctl.abort();
      audio.pause();
      if (url) URL.revokeObjectURL(url);
      if (stop.current === end) stop.current = null;
      setId((now) => (now === message ? null : now));
    };
    stop.current = end;
    setId(message);
    try {
      const { postBlob } = await import("./studio/studio-net");
      const sound = await postBlob(
        connection,
        "/audio/speech",
        { json: { model, input: words, response_format: "wav" } },
        ctl.signal,
      );
      if (ctl.signal.aborted) return;
      url = URL.createObjectURL(sound);
      audio.src = url;
      audio.onended = end;
      await audio.play();
    } catch (e) {
      if (!ctl.signal.aborted)
        toast.error(e instanceof Error ? e.message : String(e));
      end();
    }
  }
  return { id, toggle };
}
