/**
 * A change on the server can need more than the connection's credential. When one is refused (401 / 403),
 * the console asks for an admin key and sends it again. The key stays in page memory, for that address only.
 */
type Conn = { baseUrl: string; token: string };
type Ask = { resolve: (key: string | null) => void; failed: boolean };

const keys = new Map<string, string>();
const listeners = new Set<() => void>();
let asking: Ask | null = null;
let answer: Promise<string | null> | null = null;

export const pendingKeyRequest = () => asking;
export function subscribeKeyRequest(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
const emit = () => listeners.forEach((l) => l());

/** The dialog's answer; null means "leave it". */
export function answerKeyRequest(key: string | null) {
  const ask = asking;
  asking = null;
  emit();
  ask?.resolve(key?.trim() || null);
}

/** One question at a time: writes refused together share the answer. */
function ask(failed: boolean): Promise<string | null> {
  answer ??= new Promise<string | null>((resolve) => {
    asking = { resolve, failed };
    emit();
  }).finally(() => (answer = null));
  return answer;
}

/** Changes to the server itself; inference and reads are not asked about. */
export const isAdminWrite = (method: string, path: string) =>
  method !== "GET" &&
  /^\/(yunshu\/|models\/|requests\/|api\/(pull|copy|delete))/.test(path);

const refused = (error: unknown) => {
  const status = (error as { status?: unknown } | null)?.status;
  return status === 401 || status === 403;
};

export async function withAdminKey<C extends Conn, T>(
  connection: C,
  write: boolean,
  send: (connection: C) => Promise<T>,
): Promise<T> {
  const base = connection.baseUrl.trim();
  const known = keys.get(base);
  const as = (key?: string) =>
    key ? { ...connection, token: key } : connection;
  try {
    return await send(as(known));
  } catch (error) {
    if (!write || !refused(error)) throw error;
    // a kept key that is refused is a wrong or revoked one
    keys.delete(base);
    for (let failed = false; ; failed = true) {
      const key = await ask(failed);
      if (!key) throw error;
      try {
        const result = await send(as(key));
        keys.set(base, key);
        return result;
      } catch (again) {
        if (!refused(again)) {
          keys.set(base, key);
          throw again;
        }
      }
    }
  }
}

/** For tests. */
export function forgetAdminKeys() {
  keys.clear();
  answerKeyRequest(null);
}
