/** Who can reach the servers, from the addresses they were told to listen on, never from the URL alone. */
export type Exposure = "loopback" | "lan" | "unknown";

const LOOPBACK = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

export function bindScope(hostname: string): "loopback" | "lan" {
  return LOOPBACK.has(hostname.toLowerCase()) ? "loopback" : "lan";
}

export interface Binds {
  /** The engine's bind address; null when it does not say. */
  engine: string | null;
  /** The console process's bind address; null when it does not say, undefined when there is none. */
  console?: string | null;
}

/**
 * "This machine only" is a security statement: it is made only when every server there is said it listens
 * on loopback. One open bind (or a browser that is itself not on loopback) is "local network"; a silent
 * server leaves it unknown.
 */
export function exposureOf(browserHost: string, binds: Binds): Exposure {
  const known = [binds.engine, binds.console].filter(
    (h): h is string => typeof h === "string" && h !== "",
  );
  if (
    bindScope(browserHost) === "lan" ||
    known.some((h) => bindScope(h) === "lan")
  )
    return "lan";
  if (!binds.engine || (binds.console !== undefined && !binds.console))
    return "unknown";
  return "loopback";
}
