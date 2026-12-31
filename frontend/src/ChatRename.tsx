import { useState } from "react";
import { Field, Input } from "@yuhuanowo/yunui";
import type { ChatName } from "./chat-notes.ts";
import { t } from "./i18n/index.ts";
import { FormDialog } from "./settings/shared";

export default function ChatRename({
  chat,
  onClose,
  onSave,
}: {
  chat: ChatName;
  onClose: () => void;
  onSave: (title: string) => void;
}) {
  const [title, setTitle] = useState(chat.title);
  return (
    <FormDialog
      title={t("work.side.rename")}
      saveLabel={t("work.side.done")}
      ready={!!title.trim()}
      onClose={onClose}
      onSave={() => {
        onSave(title.trim());
        onClose();
      }}
    >
      <Field label={t("work.side.nameField")}>
        <Input
          autoFocus
          maxLength={120}
          value={title}
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => setTitle(e.target.value)}
        />
      </Field>
    </FormDialog>
  );
}
