import { acceptKey, askKey, type Refusal } from "./admin-key.ts";

/** Does the server take `key` as an admin key? null when it does. */
async function probe(base: string, key: string): Promise<Refusal | null> {
  const root = base.replace(/\/+$/, "").replace(/\/v1$/i, "");
  try {
    const response = await fetch(`${root}/v1/yunshu/keys`, {
      headers: { Authorization: `Bearer ${key}` },
    });
    // an older server without key management cannot be asked: the panel itself will tell
    if (response.ok || response.status === 404 || response.status === 405)
      return null;
    const body = (await response.json().catch(() => null)) as {
      error?: { message?: unknown };
      detail?: unknown;
    } | null;
    const said = body?.error?.message ?? body?.detail;
    return {
      status: response.status,
      text: typeof said === "string" ? said : "",
      retry: true,
    };
  } catch {
    return { status: undefined, text: "", retry: true };
  }
}

/** The button of a panel that needs admin rights to read: the same dialog, and the key then serves all. */
export async function requestAdminKey(baseUrl: string): Promise<boolean> {
  const base = baseUrl.trim();
  let refusal: Refusal | null = null;
  for (;;) {
    const key = await askKey(base, refusal);
    if (!key) return false;
    refusal = await probe(base, key);
    if (!refusal) {
      acceptKey(base, key);
      return true;
    }
  }
}
