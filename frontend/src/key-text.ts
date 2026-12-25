/** A pasted key with whatever came with it (a note, a shell prompt, spaces): the key itself. Anything that
 * holds no `ysk-` key (a server token) is only trimmed. */
export function cleanKey(text: string): string {
  return /ysk-[A-Za-z0-9_-]{16,}/.exec(text)?.[0] ?? text.trim();
}
