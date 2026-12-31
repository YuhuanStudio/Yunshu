/**
 * Keeps what a person types when the page redraws in the same instant.
 *
 * In Safari a chunk of the engine's feed can be waiting (as a microtask) when a key arrives. It then runs after the
 * first listener of the `input` event: the page draws itself anew, writes the old words back into the field, and React,
 * whose listener comes later, finds nothing changed. The letter is gone.
 *
 * So the first listener of all notes the field's words; whatever waited has run by the second, which puts them back
 * before React looks. The setter of the prototype is used: React's own, on the element, would hide the change from it.
 */
type Field = HTMLInputElement | HTMLTextAreaElement;

const fieldOf = (e: Event): Field | null =>
  e.target instanceof HTMLTextAreaElement ||
  (e.target instanceof HTMLInputElement &&
    !["checkbox", "radio", "file"].includes(e.target.type))
    ? e.target
    : null;

export function keepTyped(root: Window = window): void {
  let typed: { field: Field; value: string; at: number | null } | null = null;
  root.addEventListener(
    "input",
    (e) => {
      const field = fieldOf(e);
      // some kinds of field (number, email) have no caret to ask for
      typed = field && {
        field,
        value: field.value,
        at: field.selectionStart,
      };
    },
    true,
  );
  root.document.addEventListener(
    "input",
    (e) => {
      const now = typed;
      typed = null;
      if (!now || now.field !== e.target || now.field.value === now.value)
        return;
      const proto =
        now.field instanceof HTMLTextAreaElement
          ? HTMLTextAreaElement.prototype
          : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, "value")!.set!.call(
        now.field,
        now.value,
      );
      if (now.at !== null) now.field.setSelectionRange(now.at, now.at);
    },
    true,
  );
}
