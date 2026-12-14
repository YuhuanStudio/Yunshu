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
