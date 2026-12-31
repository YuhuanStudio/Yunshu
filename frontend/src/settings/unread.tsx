import { Alert, Button, StateMessage } from "@yuhuanowo/yunui";
import { GroupLabel } from "@yuhuanowo/yunui/patterns";
import type { ComponentProps } from "react";
import { AdminKeyButton } from "../AdminKeyButton";
import { t } from "../i18n/index.ts";

export type Unreadable = "loading" | "unsupported" | "denied" | "error";

/** What stands where a section could not be read (yet): the same for every section of the window. */
export function Unread({
  kind,
  loading,
  title,
  description,
  baseUrl,
  onRetry,
}: {
  kind: Unreadable;
  loading: string;
  title?: string;
  description?: string;
  /** The server address, for the button that takes an admin key. */
  baseUrl: string;
  onRetry?: () => void;
}) {
  if (kind === "loading")
    return <StateMessage status="loading" size="line" title={loading} />;
  return (
    <Alert
      variant={kind === "unsupported" ? "neutral" : "warning"}
      title={description ? title : undefined}
      actions={
        kind === "denied" ? (
          <AdminKeyButton baseUrl={baseUrl} />
        ) : kind === "error" && onRetry ? (
          <Button size="sm" variant="secondary" onClick={onRetry}>
            {t("common.retry")}
          </Button>
        ) : undefined
      }
    >
      {description ?? title}
    </Alert>
  );
}

/** A group that could not be read keeps its name; the message stands on its own, not as a box in the group's card. */
export function UnreadGroup({
  group,
  ...props
}: ComponentProps<typeof Unread> & { group: string }) {
  return (
    <section className="flex flex-col gap-2">
      <GroupLabel title={group} />
      <Unread {...props} />
    </section>
  );
}
