/** Documents the Playground attaches next to images: a PDF (its text layer, and page images for a vision model) or a plain text file. */
export const DOCUMENT_ACCEPT =
  "application/pdf,text/plain,text/markdown,text/csv,application/json,.pdf,.txt,.md,.csv,.json";
export const DOCUMENT_MAX_BYTES = 20 * 1024 * 1024;

const BY_EXTENSION: Record<string, string> = {
  pdf: "application/pdf",
  txt: "text/plain",
  md: "text/markdown",
  csv: "text/csv",
  json: "application/json",
};

/** The MIME type of a document the Playground can send, or undefined for anything else. */
export function documentMime(file: {
  name: string;
  type: string;
}): string | undefined {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  const known = BY_EXTENSION[ext];
  if (file.type && Object.values(BY_EXTENSION).includes(file.type))
    return file.type;
  if (file.type.startsWith("text/")) return file.type;
  return known;
}

/** `data:<mime>;base64,...` with the type the server should see (the browser's own may be empty). */
export function withMime(dataUrl: string, mime: string): string {
  const at = dataUrl.indexOf(",");
  return at < 0 ? dataUrl : `data:${mime};base64,${dataUrl.slice(at + 1)}`;
}

export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
export const IMAGE_MAX_BYTES = 8 * 1024 * 1024;
export const MAX_FILES = 8;

export type FileKind = "image" | "doc";

/** How a chosen file goes to a model, or why it cannot: a picture or a document that is too big or unknown. */
export function classifyFile(file: {
  name: string;
  type: string;
  size: number;
}): { kind: FileKind; mime: string } | { refused: FileKind } {
  if (IMAGE_TYPES.includes(file.type))
    return file.size > IMAGE_MAX_BYTES
      ? { refused: "image" }
      : { kind: "image", mime: file.type };
  const mime = documentMime(file);
  if (!mime || file.size > DOCUMENT_MAX_BYTES)
    return { refused: file.type.startsWith("image/") ? "image" : "doc" };
  return { kind: "doc", mime };
}

/** The file as a data URL with the type the server should see. */
export const readDataUrl = (file: Blob, mime: string) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () =>
      typeof reader.result === "string"
        ? resolve(withMime(reader.result, mime))
        : reject(Error("unreadable"));
    reader.onerror = () => reject(Error("unreadable"));
    reader.readAsDataURL(file);
  });

/** The content part of one attached file, as the chat page sends it. */
export const filePart = (f: { kind: FileKind; name: string; url: string }) =>
  f.kind === "doc"
    ? {
        type: "file" as const,
        file: { filename: f.name, file_data: f.url },
      }
    : { type: "image_url" as const, image_url: { url: f.url } };
