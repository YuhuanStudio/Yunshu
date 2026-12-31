import { useRef, useState } from "react";
import {
  Button,
  Popover,
  PopoverAnchor,
  PopoverContent,
} from "@yuhuanowo/yunui";
import {
  NotificationBell,
  NotificationItem,
  NotificationPanel,
} from "@yuhuanowo/yunui/patterns";
import {
  AlertTriangle,
  CheckCircle2,
  CircleAlert,
  Info,
  type LucideIcon,
} from "lucide-react";
import { FRESH_ROW, useFreshIds } from "./fresh-rows";
import {
  NOTIF_HREF,
  groupNotifications,
  type NotifTone,
} from "./notifications";
import { describeNotification } from "./notification-text";
import { relative } from "./i18n/format.ts";
import { t, useLocale } from "./i18n/index.ts";
import { useSignals } from "./signals";

const TONES: Record<NotifTone, { icon: LucideIcon; tint: string }> = {
  success: { icon: CheckCircle2, tint: "bg-muted text-success" },
  info: { icon: Info, tint: "bg-muted text-info" },
  warn: { icon: AlertTriangle, tint: "bg-muted text-warning" },
  error: { icon: CircleAlert, tint: "bg-muted text-error" },
};

/** The bell in the top bar: the session's events, newest first, read when the panel closes. */
export function NotificationCenter() {
  useLocale();
  const { notifications, unread, markRead, markGroup, dismissGroup, clearAll } =
    useSignals();
  const groups = groupNotifications(notifications);
  const fresh = useFreshIds(groups.map((g) => g.latest.id));
  const [open, setOpen] = useState(false);
  const anchor = useRef<HTMLDivElement>(null);
  const change = (next: boolean) => {
    setOpen(next);
    if (!next) markRead();
  };
  return (
    <Popover open={open} onOpenChange={change}>
      <PopoverAnchor asChild>
        {/* not a span: the toolbar cuts a span off as one line of words, and with it the count at the bell's corner */}
        <div ref={anchor} className="relative inline-flex" data-testid="bell">
          <NotificationBell
            className="size-7 rounded-full p-0"
            count={unread}
            max={9}
            label={
              unread
                ? t("shell.notif.bellUnread", { n: unread })
                : t("shell.notif.bell")
            }
            onClick={() => change(!open)}
          />
        </div>
      </PopoverAnchor>
      <PopoverContent
        align="end"
        sideOffset={8}
        className="w-auto min-w-0 border-0 bg-transparent p-0 shadow-none backdrop-blur-none"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          anchor.current?.querySelector("button")?.focus();
        }}
      >
        <NotificationPanel
          title={t("shell.notif.title")}
          unreadCount={unread}
          empty={!groups.length}
          labels={{
            unread: t("shell.notif.unread"),
            empty: t("shell.notif.empty"),
          }}
          footer={
            groups.length ? (
              <div className="flex items-center justify-center gap-1">
                {unread > 0 && (
                  <Button
                    size="sm"
                    variant="ghost"
                    className="my-1"
                    onClick={markRead}
                  >
                    {t("shell.notif.markAll")}
                  </Button>
                )}
                <Button
                  size="sm"
                  variant="ghost"
                  className="my-1"
                  onClick={clearAll}
                >
                  {t("shell.notif.clear")}
                </Button>
              </div>
            ) : undefined
          }
        >
          {groups.map((g) => {
            const n = g.latest;
            const { icon: Icon, tint } = TONES[n.tone];
            const { title, body } = describeNotification(n);
            return (
              <NotificationItem
                key={g.key}
                className={fresh(n.id) ? FRESH_ROW : undefined}
                icon={<Icon size={14} />}
                iconClassName={tint}
                title={g.count > 1 ? `${title} ×${g.count}` : title}
                body={body}
                time={relative((Date.now() - n.at) / 1000)}
                unread={g.unread}
                unreadLabel={t("shell.notif.unread")}
                dismissible
                dismissLabel={t("shell.busy.dismiss")}
                onDismiss={() => dismissGroup(g.key)}
                href={NOTIF_HREF[n.kind]}
                onSelect={() => {
                  markGroup(g.key);
                  change(false);
                }}
              />
            );
          })}
        </NotificationPanel>
      </PopoverContent>
    </Popover>
  );
}
