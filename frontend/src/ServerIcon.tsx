import { Suspense } from "react";
import { Plug, Server } from "lucide-react";
import { ChosenMark, hasMark } from "./ChosenMark.tsx";
import { GlyphTile } from "./GlyphTile.tsx";
import { lazyPart } from "./lazy-page";
import { useLocalStore } from "./local-store.ts";
import type { McpServer } from "./mcp-api";
import { serverMarks } from "./server-marks.ts";

// YunUI's table of marks is loaded only where a server is shown
const ServerOwnIcon = lazyPart(() => import("./ServerOwnIcon"));

/** An MCP server's icon: the one chosen for it, else its own. The box has its size from the first paint. */
export default function ServerIcon({
  server,
  size = 20,
}: {
  server: Pick<McpServer, "name" | "url">;
  size?: number;
}) {
  const mark = useLocalStore(serverMarks)[server.name];
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      {mark && hasMark(mark) ? (
        <ChosenMark mark={mark} size={size} testId="server" />
      ) : (
        <Suspense
          fallback={
            <GlyphTile glyph={server.url ? Plug : Server} size={size} />
          }
        >
          <ServerOwnIcon server={server} size={size} />
        </Suspense>
      )}
    </span>
  );
}
