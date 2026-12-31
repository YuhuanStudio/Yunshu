import { useEffect, useState } from "react";
import type { Connection } from "../api";
import { getJson } from "../studio/studio-net";
import { parseVoices, type Voice } from "./voices.ts";

/** The voices of a speech model (of the loaded one when none is named); null while asking. */
export function useVoices(
  connection: Connection,
  model: string,
  again: unknown = 0,
): Voice[] | null {
  const [got, setGot] = useState<{ for: string; voices: Voice[] } | null>(null);
  useEffect(() => {
    let live = true;
    getJson<unknown>(
      connection,
      "/audio/voices",
      undefined,
      model ? { model } : {},
    ).then(
      (p) => live && setGot({ for: model, voices: parseVoices(p) }),
      () => live && setGot({ for: model, voices: [] }),
    );
    return () => {
      live = false;
    };
  }, [connection, model, again]);
  // the list of the model shown before says nothing of this one
  return got?.for === model ? got.voices : null;
}
