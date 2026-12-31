import { useEffect, useState } from "react";
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
} from "@yuhuanowo/yunui";
import { ArrowRightFromLine } from "lucide-react";
import type { Connection } from "../api";
import { loadPlaygroundMessages, t } from "../i18n/index.ts";
import { useModelCards } from "../model-takes.ts";
import type { Engine } from "../ui";
import { continueItems, type ContinueEnv, type Subject } from "./continue.ts";

/** "Continue with": shown only when something can be done with this result now. */
export default function ContinueMenu({
  connection,
  engine,
  subject,
  here,
  onEdit,
  onTranslate,
  compact = false,
}: {
  connection: Connection;
  engine: Engine;
  subject: Subject;
  here?: ContinueEnv["here"];
  onEdit?: ContinueEnv["onEdit"];
  onTranslate?: ContinueEnv["onTranslate"];
  /** An icon among other icon buttons, rather than a worded button. */
  compact?: boolean;
}) {
  const models = engine.status?.models ?? [];
  const cards = useModelCards(connection, models);
  // the menu's words live with the chat page, which may not have been opened
  const [worded, setWorded] = useState(false);
  useEffect(
    () => void loadPlaygroundMessages().then(() => setWorded(true)),
    [],
  );
  if (!worded) return null;
  const items = continueItems(subject, {
    models,
    cards,
    here,
    onEdit,
    onTranslate,
  });
  if (!items.length) return null;
  const label = t("playground.continue.title");
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        {compact ? (
          <IconButton
            size="sm"
            label={label}
            icon={<ArrowRightFromLine size={14} />}
            data-testid="continue-with"
          />
        ) : (
          <Button size="sm" variant="outline" data-testid="continue-with">
            <ArrowRightFromLine className="size-4" />
            {label}
          </Button>
        )}
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start">
        {items.map((item) => (
          <DropdownMenuItem key={item.id} onSelect={item.run}>
            {item.icon}
            {item.label}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
