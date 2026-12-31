import { useContext, type ReactNode } from "react";
import { CapabilityIcon, ModelEntity } from "@yuhuanowo/yunui/model";
import { useCapabilities } from "./model-capabilities";
import { InSettings, LocalModelIcon } from "./ui";
import { ModelModalities } from "./ModelModalities";
import { routeHref } from "./route";
import { identityOf, useModelDirectory } from "./model-directory";

const ICON_PX = { row: 28, card: 40, header: 52 } as const;
/** Inside a page of the engine, or a settings card, a model is one line among others: its icon is near the text's height. */
const INSIDE_PX = { row: 20, card: 24, header: 36 } as const;

/**
 * A model anywhere in the console: icon, the engine's display name, the id under it (YunUI's ModelEntity).
 * Give it the id and it looks the rest up, so a request row, a log line or a setting shows the same block as
 * the library. `modalities` adds the in/out glyphs after the name.
 */
export function ModelName({
  id,
  size = "row",
  as,
  modalities = false,
  badges,
  meta,
  eyebrow,
  className,
  truncate,
  link = false,
  stretch = false,
}: {
  id: string;
  size?: "row" | "card" | "header";
  as?: "div" | "h1" | "h2" | "h3";
  modalities?: boolean;
  badges?: ReactNode;
  meta?: ReactNode;
  eyebrow?: ReactNode;
  className?: string;
  /** `"id"`: the name may wrap, the id keeps its one line. */
  truncate?: boolean | "id";
  /** Make the block a link to the model's page (#/models/<id>). */
  link?: boolean;
  /** With `link`: the link covers the whole positioned parent (a clickable card). */
  stretch?: boolean;
}) {
  useModelDirectory();
  const px = useContext(InSettings) ? INSIDE_PX : ICON_PX;
  const identity = identityOf(id);
  const capabilities = useCapabilities(id);
  // what it takes in and gives out, then what it can do, as the model picker marks them
  const glyphs = modalities ? (
    <>
      <ModelModalities identity={identity} />
      {/* a phone keeps the room for the name */}
      <span className="contents max-sm:hidden">
        {capabilities
          .filter((c) => c !== "tts" && c !== "stt")
          .map((c) => (
            <CapabilityIcon key={c} capability={c} size={12} />
          ))}
      </span>
    </>
  ) : null;
  return (
    <ModelEntity
      name={
        link ? (
          <a
            href={routeHref("models", undefined, id)}
            className={`rounded-sm outline-offset-2 hover:underline ${stretch ? "after:absolute after:inset-0 after:content-['']" : ""}`}
          >
            {identity.name}
          </a>
        ) : (
          identity.name
        )
      }
      id={identity.named ? id : undefined}
      icon={<LocalModelIcon id={id} size={px[size]} />}
      eyebrow={
        eyebrow ??
        (size === "header"
          ? [identity.developer, identity.family].filter(Boolean).join(" · ") ||
            undefined
          : undefined)
      }
      badges={
        glyphs || badges ? (
          <span className="inline-flex items-center gap-1.5">
            {glyphs}
            {badges}
          </span>
        ) : undefined
      }
      meta={meta}
      size={size}
      as={as}
      truncate={truncate}
      className={className}
    />
  );
}

/** One-line model reference for dense places (a table cell, a readout): small icon + display name, the id in the tooltip. */
export function ModelInline({
  id,
  className = "",
}: {
  id: string;
  className?: string;
}) {
  useModelDirectory();
  const identity = identityOf(id);
  return (
    <span
      title={identity.named ? `${identity.name} · ${id}` : id}
      className={`inline-flex min-w-0 max-w-full items-baseline gap-1.5 ${className}`}
    >
      <span className="flex self-center">
        <LocalModelIcon id={id} size={16} />
      </span>
      <span className="truncate">{identity.name}</span>
    </span>
  );
}
