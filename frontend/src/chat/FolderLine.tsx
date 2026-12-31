import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  CopyButton,
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@yuhuanowo/yunui";
import {
  ChevronDown,
  Folder,
  FolderPlus,
  GitBranch,
  MessageSquare,
} from "lucide-react";
import { copyLabels } from "../copy-labels.ts";
import { t } from "../i18n/index.ts";

export interface FolderChoice {
  id: string;
  name: string;
  /** Where it is, under the name. */
  path?: string;
}

/** Under the composer: the project (or folder) this conversation works in, and its branch. */
export function FolderLine({
  choices,
  value,
  none,
  branch,
  locked,
  onChange,
  onNew,
  newLabel,
}: {
  choices: readonly FolderChoice[];
  value?: string;
  /** Offers "no project" in these words. */
  none?: string;
  branch?: string;
  /** Already started there: the folder is told, not chosen. */
  locked?: boolean;
  onChange: (id: string | null) => void;
  onNew?: () => void;
  /** What `onNew` makes, where it is not a project. */
  newLabel?: string;
}) {
  const at = choices.find((c) => c.id === value);
  const Icon = at || !none ? Folder : MessageSquare;
  const label = at?.name ?? none ?? t("playground.folder.choose");
  const key = (
    <Button
      size="sm"
      variant="ghost"
      title={at?.path || label}
      className="min-w-0"
      data-testid="composer-folder"
    >
      <Icon aria-hidden className="size-3.5 shrink-0" />
      <span className="truncate">{label}</span>
      {!locked && <ChevronDown aria-hidden className="size-3 shrink-0" />}
    </Button>
  );
  return (
    <div className="flex min-w-0 items-center gap-1 px-1.5 pt-1">
      {locked && at ? (
        <Popover>
          <PopoverTrigger asChild>{key}</PopoverTrigger>
          <PopoverContent side="top" align="start" className="w-80">
            <p className="m-0 text-xs text-muted-foreground">
              {t("playground.folder.in")}
            </p>
            <div className="flex items-center gap-2">
              <p className="my-1 min-w-0 flex-1 font-mono text-xs [overflow-wrap:anywhere]">
                {at.path || at.name}
              </p>
              <CopyButton
                iconOnly
                size="sm"
                value={at.path || at.name}
                labels={copyLabels()}
              />
            </div>
          </PopoverContent>
        </Popover>
      ) : (
        <DropdownMenu modal={false}>
          <DropdownMenuTrigger asChild>{key}</DropdownMenuTrigger>
          <DropdownMenuContent
            side="top"
            align="start"
            className="max-h-[60vh] w-72 overflow-y-auto"
          >
            <DropdownMenuRadioGroup
              value={at?.id ?? ""}
              onValueChange={(v) => onChange(v || null)}
            >
              {none && (
                <DropdownMenuRadioItem value="">
                  <MessageSquare aria-hidden className="size-3.5 shrink-0" />
                  {none}
                </DropdownMenuRadioItem>
              )}
              {choices.map((c) => (
                <DropdownMenuRadioItem
                  key={c.id}
                  value={c.id}
                  title={c.path}
                  data-lines={c.path ? 2 : undefined}
                >
                  <Folder aria-hidden className="size-3.5 shrink-0" />
                  <span className="flex min-w-0 flex-col items-start">
                    <span className="max-w-full truncate">{c.name}</span>
                    {c.path && (
                      <span className="max-w-full truncate text-xs text-muted-foreground">
                        {c.path}
                      </span>
                    )}
                  </span>
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
            {onNew && (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={onNew}>
                  <FolderPlus size={14} />
                  {newLabel ?? t("playground.folder.new")}
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
      {branch && (
        <span className="flex min-w-0 items-center gap-1.5 px-2 text-xs text-muted-foreground">
          <GitBranch aria-hidden className="size-3.5 shrink-0" />
          <span className="truncate">{branch}</span>
        </span>
      )}
    </div>
  );
}
