import { useCachedIcon } from "./icon-connection";
import { useEffect, useState } from "react";
import {
  AudioLines,
  Boxes,
  Box,
  Image as ImageIcon,
  ListOrdered,
  MessageSquare,
  Video,
  type LucideIcon,
} from "lucide-react";
import { identityOf, modalitiesOf } from "./model-directory";
import { GlyphTile } from "./GlyphTile";
import { ModelIcon, getModelIconPath } from "@yuhuanowo/yunui/model";

// YunUI's ModelIcon defaults to jsDelivr; the console is local-first, so
// resolve the icon files that ship in the package to bundled asset URLs. Each
// icon loads on demand, so the files are not inlined into one chunk.
const bundledIcons = {
  ...import.meta.glob<string>(
    "../node_modules/@yuhuanowo/yunui/icons/models/*.{webp,png,jpeg}",
    { query: "?url", import: "default" },
  ),
  // Brand tiles for developers without model-family art (Cloudflare, Liquid AI, BAAI ...): only the ones a local
  // model is likely to come from, so the bundle does not carry every provider.
  ...import.meta.glob<string>(
    "../node_modules/@yuhuanowo/yunui/icons/providers/{cloudflare,liquid,baai,ai2,ibm,upstage,jina,huggingface}.webp",
    { query: "?url", import: "default" },
  ),
};
const iconByKey = new Map(
  Object.entries(bundledIcons).map(([path, load]) => [
    path.split("/icons/")[1] ?? path,
    load,
  ]),
);

/** The model's icon file: the one YunUI ships, else the developer's own avatar; null while there is none. */
function useIconFile(id: string) {
  const identity = identityOf(id);
  // The developer comes from the engine (the checkpoint's own card); the icon from YunUI's registry.
  const path = getModelIconPath(identity.developer, id);
  const file = path?.replace(/^\/icons\//, "");
  const [bundledFailed, setBundledFailed] = useState(false);
  const [bundledUrl, setBundledUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const hasBundled = !!file && iconByKey.has(file);
  const fallback = useCachedIcon(
    "hf",
    !hasBundled || bundledFailed ? (identity.developerHfOwner ?? null) : null,
  );
  useEffect(() => {
    let live = true;
    setBundledUrl(null);
    setBundledFailed(false);
    setFailed(false);
    const load = file ? iconByKey.get(file) : undefined;
    void load?.().then(
      (value) => {
        if (live) setBundledUrl(value);
      },
      () => {
        if (live) setBundledFailed(true);
      },
    );
    return () => {
      live = false;
    };
  }, [file, id]);
  const url = hasBundled && !bundledFailed ? bundledUrl : fallback;
  return {
    url: failed ? null : url,
    developer: identity.developer ?? "",
    onError: () => {
      if (url !== fallback) setBundledFailed(true);
      else setFailed(true);
    },
  };
}

/** The same file for a place that takes a URL (ModelCard's developer mark). */
export const useModelIconUrl = (id: string) => useIconFile(id).url;

export default function LocalModelIcon({
  id,
  size = 28,
}: {
  id: string;
  size?: number;
}) {
  const { url, developer, onError } = useIconFile(id);
  // The slot has its final size from the first paint. Until the icon file loads, and for a family YunUI has no
  // icon for (Kokoro, Z-Image, an unknown fine-tune), a neutral tile with the modality glyph fills it, so no
  // row is ever left without an icon and nothing around it moves when the file arrives.
  if (!url) return <ModalityTile id={id} size={size} />;
  return (
    <span
      data-icon-slot=""
      onErrorCapture={onError}
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      <ModelIcon
        iconUrl={url}
        developer={developer}
        provider={developer}
        size={size}
        rounded
      />
    </span>
  );
}

const GLYPH: Record<string, LucideIcon> = {
  text: MessageSquare,
  image: ImageIcon,
  audio: AudioLines,
  video: Video,
  embedding: Boxes,
  score: ListOrdered,
};

/** A neutral tile with the glyph of what the model gives out (its first output modality). */
function ModalityTile({ id, size }: { id: string; size: number }) {
  const identity = identityOf(id);
  const { outputs, inputs } = modalitiesOf(identity);
  // A speech or image model is drawn by what it makes; a text model by chat.
  const out = outputs.find((m) => m !== "text") ?? outputs[0] ?? inputs[0];
  return <GlyphTile glyph={(out && GLYPH[out]) || Box} size={size} />;
}
