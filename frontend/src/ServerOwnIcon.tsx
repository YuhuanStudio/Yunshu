import { getIconPath } from "@yuhuanowo/yunui/ai";
import { Plug, Server } from "lucide-react";
import { GlyphTile } from "./GlyphTile.tsx";
import { useCachedIcon } from "./icon-connection";
import LocalProviderIcon from "./LocalProviderIcon";
import type { McpServer } from "./mcp-api";
import { serviceOf, siteOf } from "./server-marks.ts";

/** A server's icon when none was chosen: its service's mark, one under its own name, its site's icon, else a plug. */
export default function ServerOwnIcon({
  server,
  size,
}: {
  server: Pick<McpServer, "name" | "url">;
  size: number;
}) {
  const site = siteOf(server.url);
  const known = [serviceOf(server.url), server.name.toLowerCase()].find(
    (id) => id && getIconPath(id),
  );
  const picture = useCachedIcon("site", known ? null : site);
  if (known) return <LocalProviderIcon id={known} size={size} />;
  if (!picture)
    return <GlyphTile glyph={server.url ? Plug : Server} size={size} />;
  return (
    <img
      src={picture}
      alt=""
      draggable={false}
      data-testid="server-site-icon"
      className="shrink-0 rounded-md object-contain"
      style={{ width: size, height: size }}
    />
  );
}
