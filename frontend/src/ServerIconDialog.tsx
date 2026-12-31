import { toast } from "@yuhuanowo/yunui";
import { smallPicture } from "./group-picture.ts";
import { t } from "./i18n/index.ts";
import IconDialog from "./IconDialog";
import { useLocalStore } from "./local-store.ts";
import type { McpServer } from "./mcp-api";
import { pickFiles } from "./pick-files.ts";
import { markServer, serverMarks } from "./server-marks.ts";
import ServerIcon from "./ServerIcon";

/** Choose the icon of an MCP server; its own is the service's mark or its site's icon. */
export default function ServerIconDialog({
  server,
  onClose,
}: {
  server: McpServer;
  onClose: () => void;
}) {
  const mark = useLocalStore(serverMarks)[server.name] ?? {};
  return (
    <IconDialog
      title={t("mcp.iconTitle", { name: server.name })}
      own={t("mcp.iconOwn")}
      face={<ServerIcon server={server} size={64} />}
      mark={mark}
      testId="server-icon-dialog"
      onChange={(change) => markServer(server.name, change)}
      onUpload={() =>
        pickFiles({ accept: "image/*" }, ([file]) => {
          if (!file) return;
          smallPicture(file).then(
            (picture) => markServer(server.name, { picture, icon: undefined }),
            () => toast.error(t("groups.icon.failed")),
          );
        })
      }
      onClose={onClose}
    />
  );
}
