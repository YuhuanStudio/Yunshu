/** Files a person sends to an agent: read here, at most four of 8 MB each, as the console takes them. */
export interface Attached {
  name: string;
  mime: string;
  /** base64 */
  data: string;
}

export const MAX_ATTACHED = 4;
export const MAX_ATTACHED_BYTES = 8 * 1024 * 1024;

export function readAttached(file: File): Promise<Attached> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () =>
      resolve({
        name: file.name,
        mime: file.type,
        data: String(reader.result).split(",")[1] ?? "",
      });
    reader.readAsDataURL(file);
  });
}
