import { Pressable } from "@yuhuanowo/yunui";
import { SessionItem } from "@yuhuanowo/yunui/patterns";
import { MessageSquare } from "lucide-react";
import type { ChatName } from "./chat-notes.ts";
import { t, type Locale } from "./i18n/index.ts";
import { ago } from "./project-time.ts";
import { routeHref } from "./route.ts";

/** Conversations as rows: the name is the button, over its whole line. */
export function ProjectChats({
  chats,
  locale,
}: {
  chats: readonly ChatName[];
  locale: Locale;
}) {
  return chats.map((chat) => (
    <SessionItem
      key={chat.id}
      variant="row"
      icon={<MessageSquare size={14} />}
      name={
        <Pressable
          data-testid="project-chat"
          className="block w-full truncate text-left after:absolute after:inset-0 focus-visible:underline"
          onClick={() => {
            location.hash = routeHref("playground", {
              action: "open",
              chat: chat.id,
            });
          }}
        >
          {chat.title || t("playground.library.history.untitled")}
        </Pressable>
      }
      time={ago(chat.at, locale)}
    />
  ));
}
