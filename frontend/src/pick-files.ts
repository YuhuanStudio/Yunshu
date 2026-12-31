/**
 * The system's file dialog, opened from a menu item or a button of the page. YunUI's FileDropzone draws its
 * own trigger and cannot be opened from a menu, so the dialog is asked for with an input that is never a
 * control on the page: it is out of sight, out of the tab order, and gone once the dialog closes. Call it
 * from the click itself (Safari opens a dialog only then).
 */
export function pickFiles(
  options: { accept?: string; multiple?: boolean; folder?: boolean },
  onFiles: (files: File[]) => void,
): void {
  const input = document.createElement("input");
  input.type = "file";
  input.hidden = true;
  if (options.accept) input.accept = options.accept;
  input.multiple = !!options.multiple;
  // the folder picker: no standard attribute for it in the DOM types
  if (options.folder) input.setAttribute("webkitdirectory", "");
  input.addEventListener("change", () => {
    const files = [...(input.files ?? [])];
    input.remove();
    if (files.length) onFiles(files);
  });
  input.addEventListener("cancel", () => input.remove());
  // one dialog at a time: a dialog closed without a word leaves no input behind
  document.querySelector("input[data-file-pick]")?.remove();
  input.dataset.filePick = "";
  document.body.append(input);
  input.click();
}
