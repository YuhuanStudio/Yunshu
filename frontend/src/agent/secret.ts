/**
 * The secrets of the agent sessions this browser started. The answer that creates a session carries its secret once;
 * approving, "allow edits" and leaving plan mode send it back. Another tab of this browser shares the store.
 */
import { localStore } from "../local-store.ts";

type Secrets = Readonly<Record<string, string>>;
/** Sessions end with the console process, so only the newest are worth keeping. */
const KEPT = 32;

export const secrets = localStore<Secrets>(
  "yunshu.agent.secrets",
  {},
  (v): v is Secrets =>
    typeof v === "object" &&
    v !== null &&
    Object.values(v).every((x) => typeof x === "string"),
);

export const keepSecret = (id: string, secret: string) =>
  secrets.set((now) =>
    Object.fromEntries([...Object.entries(now), [id, secret]].slice(-KEPT)),
  );

export const dropSecret = (id: string) =>
  secrets.set((now) =>
    Object.fromEntries(Object.entries(now).filter(([k]) => k !== id)),
  );

export const secretHeaders = (id: string): Record<string, string> => {
  const secret = secrets.get()[id];
  return secret ? { "X-Yunshu-Approval-Secret": secret } : {};
};

/** Takes the secret out of the answer that carries it, so it is nowhere else in the page. */
export function keptFrom<T extends { id: string; approval_secret?: string }>(
  made: T,
): Omit<T, "approval_secret"> {
  const { approval_secret: secret, ...rest } = made;
  if (secret) keepSecret(made.id, secret);
  return rest;
}

/** Whether this browser may say yes in a session: from another machine the admin key is enough. */
export const mayApprove = (
  session: { id: string; approval_needs_secret?: boolean },
  held: Secrets,
) => !session.approval_needs_secret || Boolean(held[session.id]);
