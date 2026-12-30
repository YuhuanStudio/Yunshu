import { useEffect, useRef, useState } from "react";
import { librarySync, type LibrarySync } from "../library-sync.ts";
import { newId, type Library, type Preset } from "../playground-library.ts";

/** The saved presets of the chat page (`/` applies one), edited here as named system prompts. */
export function useTemplates(baseUrl: string) {
  const [presets, setPresets] = useState<Preset[] | null>(null);
  const [stored, setStored] = useState(true);
  const library = useRef<Library>({ presets: [], history: [] });
  const sync = useRef<LibrarySync | null>(null);
  useEffect(() => {
    const made = librarySync(baseUrl, {
      show: (next) => {
        library.current = next;
        setPresets(next.presets);
      },
      stored: setStored,
      forked: () => undefined,
    });
    sync.current = made;
    return () => {
      sync.current = null;
      made.close();
    };
  }, [baseUrl]);
  const change = (next: (now: Preset[]) => Preset[]) => {
    const before = library.current;
    const after = { ...before, presets: next(before.presets) };
    library.current = after;
    setPresets(after.presets);
    sync.current?.save(before, after);
  };
  return {
    presets,
    stored,
    add(name: string) {
      const id = newId();
      change((now) => [
        {
          id,
          name,
          system: "",
          temperature: 0.7,
          maxTokens: null,
          thinking: "auto",
          format: "text",
          model: "",
        },
        ...now,
      ]);
      return id;
    },
    update: (id: string, next: Partial<Preset>) =>
      change((now) => now.map((p) => (p.id === id ? { ...p, ...next } : p))),
    remove: (id: string) => change((now) => now.filter((p) => p.id !== id)),
  };
}
