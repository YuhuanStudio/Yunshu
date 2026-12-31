const OPEN_KEY = "yunshu.console.playground.open:";
/** The conversation on screen, per service address and browser tab: a reload comes back to it. */
export function openConversation(
  baseUrl: string,
  id?: string | null,
): string | null {
  try {
    if (id === null) sessionStorage.removeItem(OPEN_KEY + baseUrl);
    else if (id) sessionStorage.setItem(OPEN_KEY + baseUrl, id);
    return sessionStorage.getItem(OPEN_KEY + baseUrl);
  } catch {
    return null;
  }
}
