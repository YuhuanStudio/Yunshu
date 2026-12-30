import { useState, type ReactNode } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  IconButton,
  IconTile,
  confirm,
} from "@yuhuanowo/yunui";
import { SettingRow } from "@yuhuanowo/yunui/patterns";
import { Ellipsis, Trash2 } from "lucide-react";
import { t } from "../i18n/index.ts";

export const newId = () =>
  `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;

export { listOf } from "../list-of.ts";

export const askRemove = (name: string) =>
  confirm({
    title: t("providers.removeTitle", { name }),
    message: t("providers.removeHelp"),
    variant: "danger",
    confirmText: t("providers.remove"),
    cancelText: t("work.cancel"),
  });

/** A small form over the settings window: saving says what is missing, a click outside keeps it open. */
export function FormDialog({
  title,
  logo,
  sub,
  wide,
  footnote,
  lead,
  onClose,
  onSave,
  onEscape,
  saveLabel,
  ready = true,
  children,
}: {
  title: string;
  logo?: ReactNode;
  sub?: ReactNode;
  wide?: boolean;
  footnote?: ReactNode;
  /** A button at the footer's left (a test of what was typed). */
  lead?: ReactNode;
  onClose: () => void;
  /** Returns what keeps it from being saved, or nothing when it was. */
  onSave: () => string | void;
  /** False while there is nothing yet to save. */
  ready?: boolean;
  /** A form reached from a list goes back to it. */
  onEscape?: () => void;
  saveLabel: string;
  children: ReactNode;
}) {
  const [error, setError] = useState("");
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("settings.admin.dismiss")}
        className={wide ? "max-w-2xl" : undefined}
        onInteractOutside={(e) => e.preventDefault()}
        onEscapeKeyDown={(e) => {
          if (!onEscape) return;
          e.preventDefault();
          onEscape();
        }}
      >
        <form
          className="contents"
          onChange={() => setError("")}
          onSubmit={(e) => {
            e.preventDefault();
            if (ready) setError(onSave() || "");
          }}
        >
          <DialogHeader>
            <DialogTitle>
              {logo && (
                <span
                  className="mr-2 inline-flex align-middle"
                  aria-hidden="true"
                >
                  {logo}
                </span>
              )}
              {title}
            </DialogTitle>
            {sub && <p className="m-0 text-xs text-muted-foreground">{sub}</p>}
          </DialogHeader>
          <div className="flex flex-col gap-4">
            {children}
            {error && <Alert variant="error">{error}</Alert>}
          </div>
          <DialogFooter>
            {footnote && (
              <span className="mr-auto text-xs text-muted-foreground">
                {footnote}
              </span>
            )}
            {lead && <span className="mr-auto">{lead}</span>}
            <Button type="button" variant="ghost" size="sm" onClick={onClose}>
              {t("work.cancel")}
            </Button>
            <Button type="submit" size="sm" disabled={!ready}>
              {saveLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/** A row's "more" button: the menu's own entries, then removal behind a rule. */
export function RowMenu({
  name,
  items,
  onRemove,
  removeDisabled,
}: {
  name: string;
  items: {
    label: string;
    icon: ReactNode;
    disabled?: boolean;
    onSelect: () => void;
  }[];
  onRemove: () => void;
  removeDisabled?: boolean;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <IconButton
          size="sm"
          label={t("providers.more", { name })}
          icon={<Ellipsis />}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {items.map((x) => (
          <DropdownMenuItem
            key={x.label}
            disabled={x.disabled}
            onSelect={x.onSelect}
          >
            {x.icon}
            {x.label}
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem
          className="text-error"
          disabled={removeDisabled}
          onSelect={onRemove}
        >
          <Trash2 size={14} />
          {t("providers.remove")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** A menu entry that says under its name what it does. */
export const MenuWords = ({ label, desc }: { label: string; desc: string }) => (
  <span className="flex min-w-0 flex-col">
    <span>{label}</span>
    <span className="text-xs text-muted-foreground">{desc}</span>
  </span>
);

/** A settings page's own heading: its title, what it is for, and the page's main action. */
export function PageTitle({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex min-w-0 flex-1 basis-64 flex-col gap-0.5">
        <h2 className="m-0 text-base font-semibold">{title}</h2>
        <p className="m-0 text-xs text-muted-foreground">{description}</p>
      </div>
      {action}
    </div>
  );
}

/** What a group of settings is about, at the right of its name. */
export const GroupNote = ({ children }: { children: ReactNode }) => (
  <span className="min-w-0 text-right text-xs text-muted-foreground">
    {children}
  </span>
);

/** One thing in a list of them (a server, a host, a skill, a source): YunUI's setting row, its picture by its name. */
export function EntityRow({
  icon,
  name,
  line,
  control,
  stack,
  children,
  ...props
}: {
  icon: ReactNode;
  name: ReactNode;
  /** What is said of it, under its name. */
  line?: ReactNode;
  control?: ReactNode;
  stack?: boolean;
  /** Under the row, inside its rule (a key field, a note). */
  children?: ReactNode;
} & { [data: `data-${string}`]: string | undefined }) {
  return (
    <div {...props} className="border-b border-hairline last:border-b-0">
      <SettingRow
        divider={false}
        stack={stack}
        title={
          <span className="flex items-center gap-3">
            <IconTile size="sm" aria-hidden="true">
              {icon}
            </IconTile>
            <span className="flex min-w-0 flex-1 flex-col">
              <span className="min-w-0 break-words">{name}</span>
              {line != null && (
                <span className="min-w-0 text-xs font-normal break-words text-muted-foreground">
                  {line}
                </span>
              )}
            </span>
          </span>
        }
        control={control}
      />
      {children}
    </div>
  );
}
