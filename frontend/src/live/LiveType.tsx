import { useState, type FormEvent } from "react";
import { Button, IconButton, Input } from "@yuhuanowo/yunui";
import { X } from "lucide-react";
import { t } from "../i18n/index.ts";

/** What was pasted or dropped, waiting to be sent: pictures, and the words of text files. */
export interface Attached {
  images: string[];
  files: { name: string; text: string }[];
}
export const NOTHING: Attached = { images: [], files: [] };

const FILE_CHARS = 4000;

/** Pictures as data URIs, anything that reads as text as its words; the rest is left out. */
export async function readFiles(
  files: readonly File[],
  sees: boolean,
): Promise<{ read: Attached; refused: number }> {
  const read: Attached = { images: [], files: [] };
  let refused = 0;
  for (const file of files) {
    if (file.type.startsWith("image/") && sees)
      read.images.push(
        await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () => reject(reader.error);
          reader.readAsDataURL(file);
        }),
      );
    else if (/^text\/|json|xml|csv|yaml/.test(file.type) || !file.type)
      read.files.push({
        name: file.name,
        text: (await file.text()).slice(0, FILE_CHARS),
      });
    else refused++;
  }
  return { read, refused };
}

export const join = (a: Attached, b: Attached): Attached => ({
  images: [...a.images, ...b.images],
  files: [...a.files, ...b.files],
});

/**
 * Type during the conversation; paste or drop a picture or a text file. This is the one place words are typed in a
 * call: the chat agent's shared `ChatComposer` with mentions takes it over here.
 */
export function TypeBar({
  attached,
  onAdd,
  onClear,
  onSend,
}: {
  attached: Attached;
  onAdd: (files: File[]) => void;
  onClear: () => void;
  onSend: (text: string, images: string[]) => void;
}) {
  const [text, setText] = useState("");
  const some = attached.images.length + attached.files.length > 0;
  return (
    <form
      className="flex w-full max-w-xl flex-col gap-2"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        if (!text.trim() && !some) return;
        onSend(
          [text, ...attached.files.map((f) => `${f.name}:\n${f.text}`)]
            .filter(Boolean)
            .join("\n\n"),
          attached.images,
        );
        setText("");
        onClear();
      }}
      data-testid="voice-type"
    >
      {some && (
        <div className="flex items-center gap-2" data-testid="voice-attached">
          {attached.images.map((src, i) => (
            <img
              key={i}
              src={src}
              alt=""
              className="size-12 rounded-md object-cover"
            />
          ))}
          <span className="text-muted-foreground min-w-0 truncate text-xs">
            {attached.files.map((f) => f.name).join(" · ")}
          </span>
          <IconButton
            size="sm"
            label={t("studio.live.type.clear")}
            icon={<X />}
            onClick={onClear}
          />
        </div>
      )}
      <div className="flex items-center gap-2">
        <Input
          autoFocus
          className="min-w-0 flex-1"
          aria-label={t("studio.live.type.open")}
          placeholder={t("studio.live.type.placeholder")}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onPaste={(e) => {
            const files = [...e.clipboardData.files];
            if (files.length) {
              e.preventDefault();
              onAdd(files);
            }
          }}
        />
        <Button type="submit" disabled={!text.trim() && !some}>
          {t("studio.live.type.send")}
        </Button>
      </div>
    </form>
  );
}
