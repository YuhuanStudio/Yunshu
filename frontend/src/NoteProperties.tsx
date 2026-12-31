import { useState } from "react";
import {
  Badge,
  Button,
  Checkbox,
  DatePicker,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  Input,
  Picker,
  toast,
  Pressable,
} from "@yuhuanowo/yunui";
import { InspectorRow, InspectorSection } from "@yuhuanowo/yunui/patterns";
import { ChevronRight, Pencil, Trash2 } from "lucide-react";
import { t } from "./i18n/index.ts";
import {
  asType,
  PROPERTY_TYPES,
  propsOf,
  splitList,
  type NoteProperty,
  type PropertyType,
} from "./noteProps.ts";
import {
  changeNote,
  newId,
  noteDesk,
  type Note,
  type NoteDesk,
} from "./noteStore.ts";

/** A property's control: as wide as the date field beside it. */
const field = "w-56 max-w-full min-w-0";

const nameTaken = (list: NoteProperty[], name: string, id?: string) => {
  const want = name.trim().toLowerCase();
  return (
    want === "tags" ||
    list.some((p) => p.id !== id && p.name.trim().toLowerCase() === want)
  );
};

/** Typed as one line with commas; the line is only split again, never rewritten under the caret. */
function ListValue({
  value,
  label,
  onChange,
}: {
  value: string[];
  label: string;
  onChange: (value: string[]) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <Input
      aria-label={label}
      placeholder={t("notes.prop.listHint")}
      className={field}
      value={draft ?? value.join(", ")}
      onChange={(e) => {
        setDraft(e.target.value);
        onChange(splitList(e.target.value));
      }}
      onBlur={() => setDraft(null)}
    />
  );
}

function Value({
  property: p,
  onChange,
}: {
  property: NoteProperty;
  onChange: (next: NoteProperty) => void;
}) {
  const label = t("notes.prop.valueOf", { name: p.name });
  if (p.type === "checkbox")
    return (
      <span className="flex h-7 items-center px-1.5">
        <Checkbox
          aria-label={label}
          checked={p.value}
          onCheckedChange={(value) => onChange({ ...p, value })}
        />
      </span>
    );
  if (p.type === "list")
    return (
      <ListValue
        value={p.value}
        label={label}
        onChange={(value) => onChange({ ...p, value })}
      />
    );
  if (p.type === "date")
    return (
      <DatePicker
        size="sm"
        clearable
        aria-label={label}
        className={field}
        placeholder={t("notes.prop.empty")}
        labels={{ clear: t("notes.clear") }}
        value={p.value as never}
        onChange={(value) => onChange({ ...p, value })}
      />
    );
  return (
    <Input
      aria-label={label}
      placeholder={t("notes.prop.empty")}
      type={p.type === "number" ? "number" : "text"}
      className={field}
      value={p.value}
      onChange={(e) => onChange({ ...p, value: e.target.value })}
    />
  );
}

/** A property's name, which opens what can be done with it. */
function Name({
  property: p,
  list,
  save,
}: {
  property: NoteProperty;
  list: NoteProperty[];
  save: (list: NoteProperty[]) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const set = (next: NoteProperty) =>
    save(list.map((o) => (o.id === p.id ? next : o)));
  const done = () => {
    const name = draft?.trim();
    if (name && nameTaken(list, name, p.id)) toast.error(t("notes.prop.taken"));
    else if (name) set({ ...p, name });
    setDraft(null);
  };
  if (draft !== null)
    return (
      <Input
        autoFocus
        aria-label={t("notes.prop.name")}
        className={field}
        value={draft}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={done}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === "Enter") done();
          if (e.key === "Escape") setDraft(null);
        }}
      />
    );
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          size="sm"
          variant="ghost"
          className="min-w-0 justify-start text-muted-foreground"
          title={p.name}
        >
          <span className="truncate">{p.name}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        onCloseAutoFocus={(e) => e.preventDefault()}
      >
        <DropdownMenuRadioGroup
          value={p.type}
          onValueChange={(type) => set(asType(p, type as PropertyType))}
        >
          {PROPERTY_TYPES.map((type) => (
            <DropdownMenuRadioItem key={type} value={type}>
              {/* i18n-keys: notes.prop.types. */}
              {t(`notes.prop.types.${type}`)}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => setTimeout(() => setDraft(p.name))}>
          <Pencil size={14} />
          {t("notes.rename")}
        </DropdownMenuItem>
        <DropdownMenuItem
          className="text-error"
          onSelect={() => save(list.filter((o) => o.id !== p.id))}
        >
          <Trash2 size={14} />
          {t("notes.delete")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The line under a title: its tags, and the other properties behind a word. */
export function NoteProperties({
  note,
  notes,
  desk,
  onTag,
}: {
  note: Note;
  notes: readonly Note[];
  desk: NoteDesk;
  onTag: (tag: string) => void;
}) {
  const list = propsOf(note);
  const shown = !!desk.propsOpen;
  const save = (properties: NoteProperty[]) =>
    changeNote(note.id, { properties });
  const addTag = (text: string) => {
    const tag = text
      .trim()
      .replace(/^#+/, "")
      .replace(/[,[\]]/g, "");
    if (tag && !note.tags.includes(tag))
      changeNote(note.id, { tags: [...note.tags, tag] });
  };
  const addProperty = (text: string) => {
    const next = text.trim();
    if (!next) return;
    if (nameTaken(list, next)) return void toast.error(t("notes.prop.taken"));
    save([...list, { id: newId(), name: next, type: "text", value: "" }]);
  };
  /** YunUI's Picker as a way to add: choose one already used, or type a new one. */
  const adder = (
    label: string,
    used: string[],
    add: (text: string) => void,
    className?: string,
  ) => (
    <Picker
      className={className}
      aria-label={label}
      size="sm"
      variant="ghost"
      panelWidth="auto"
      value=""
      options={used.map((x) => ({ value: x, label: x }))}
      searchable
      allowCustom={(text) => !!text.trim()}
      onChange={add}
      labels={{
        placeholder: label,
        search: label,
        clearSearch: t("notes.clear"),
        noResults: t("notes.prop.typeNew"),
        create: (text) => t("notes.prop.create", { name: text }),
      }}
    />
  );
  const tags = [...new Set(notes.flatMap((n) => n.tags))].filter(
    (tag) => !note.tags.includes(tag),
  );
  const names = [
    ...new Set(notes.flatMap((n) => propsOf(n).map((p) => p.name))),
  ].filter((n) => !nameTaken(list, n));
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-start gap-2">
        <div
          className="flex min-w-0 flex-1 flex-wrap items-center gap-2"
          role="group"
          aria-label={t("notes.prop.tags")}
        >
          {note.tags.map((tag) => (
            <Badge
              key={tag}
              size="md"
              variant="secondary"
              removeLabel={t("notes.removeTag", { tag })}
              onRemove={() =>
                changeNote(note.id, {
                  tags: note.tags.filter((x) => x !== tag),
                })
              }
            >
              <Pressable
                className="cursor-pointer"
                title={t("notes.findTag", { tag })}
                onClick={() => onTag(tag)}
              >
                #{tag}
              </Pressable>
            </Badge>
          ))}
          {/* first in its row, its words begin where the title does */}
          {adder(
            t("notes.addTag"),
            tags,
            addTag,
            note.tags.length ? undefined : "-ml-3",
          )}
        </div>
        <Button
          size="sm"
          variant="ghost"
          className="text-muted-foreground"
          aria-expanded={shown}
          data-testid="note-props"
          onClick={() =>
            noteDesk.set((d) => ({ ...d, propsOpen: !d.propsOpen }))
          }
        >
          {t("notes.prop.title")}
          {list.length > 0 && (
            <span className="tabular-nums">{list.length}</span>
          )}
          <ChevronRight size={14} className={shown ? "rotate-90" : ""} />
        </Button>
      </div>
      {shown && (
        <InspectorSection
          columns={1}
          role="group"
          aria-label={t("notes.prop.title")}
        >
          {list.map((p) => (
            <InspectorRow
              key={p.id}
              label={<Name property={p} list={list} save={save} />}
            >
              <Value
                key={p.type}
                property={p}
                onChange={(next) =>
                  save(list.map((o) => (o.id === next.id ? next : o)))
                }
              />
            </InspectorRow>
          ))}
          <div className="col-span-full">
            {adder(t("notes.prop.add"), names, addProperty)}
          </div>
        </InspectorSection>
      )}
    </div>
  );
}
