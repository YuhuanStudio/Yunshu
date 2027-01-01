import {
  createContext,
  type ImgHTMLAttributes,
  useContext,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { buildUrl, type Connection } from "./api";

export const IconConnection = createContext<Connection | null>(null);

/** Fetch through the selected engine with its credentials; never put tokens in image URLs. */
export function useCachedIcon(
  kind: "hf" | "site",
  name: string | null,
): string | null {
  const connection = useContext(IconConnection);
  const key = JSON.stringify([
    connection?.baseUrl,
    connection?.token,
    kind,
    name,
  ]);
  const [result, setResult] = useState<{ key: string; url: string } | null>(
    null,
  );
  useEffect(() => {
    setResult(null);
    if (!connection || !name) return;
    const controller = new AbortController();
    let objectUrl: string | null = null;
    const headers = new Headers();
    if (connection.token.trim())
      headers.set("Authorization", `Bearer ${connection.token.trim()}`);
    void Promise.resolve()
      .then(() =>
        fetch(
          buildUrl(
            connection,
            `/yunshu/icons/${kind}/${encodeURIComponent(name)}`,
          ),
          { headers, signal: controller.signal },
        ),
      )
      .then((response) => {
        if (!response.ok) throw new Error("Icon unavailable");
        return response.blob();
      })
      .then((blob) => {
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setResult({ key, url: objectUrl });
      })
      .catch(() => {});
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [connection?.baseUrl, connection?.token, kind, name]);
  return result?.key === key ? result.url : null;
}

/** Icons fetched with the engine's key, by the address they stand at. YunUI takes only web addresses for a picture, never a
 *  `blob:` one, so it is given the address and `HeldImage` shows what was fetched from there. */
const heldPictures = new Map<string, string>();
const siteAddress = (connection: Connection, domain: string) =>
  String(
    new URL(
      String(
        buildUrl(
          connection,
          `/yunshu/icons/site/${encodeURIComponent(domain)}`,
        ),
      ),
      location.href,
    ),
  );

/** YunUI's picture element. */
export const HeldImage = ({
  src,
  alt,
  unoptimized: _,
  ...rest
}: ImgHTMLAttributes<HTMLImageElement> & { unoptimized?: boolean }) => (
  <img src={(src && heldPictures.get(src)) ?? src} alt={alt ?? ""} {...rest} />
);

const SITE_ICON_CAP = 200;
const siteIcons = new Map<string, string>();
const siteIconPending = new Set<string>();
const siteIconListeners = new Set<() => void>();
let siteIconVersion = 0;

function notifySiteIcons() {
  siteIconVersion += 1;
  for (const listener of siteIconListeners) listener();
}

/**
 * Site favicons for rows built outside a component (the Playground's cited sources).
 * Returns the address of `domain`'s icon once it is here (`HeldImage` shows it), or undefined while it loads or
 * when the engine has none; a load starts at the first call and re-renders the
 * subscriber through `useSiteIcons`.
 */
function siteIconFor(
  connection: Connection | null,
  domain: string,
  load: boolean,
): string | undefined {
  if (!connection || !domain) return undefined;
  const key = JSON.stringify([connection.baseUrl, connection.token, domain]);
  const hit = siteIcons.get(key);
  if (hit !== undefined)
    return hit ? siteAddress(connection, domain) : undefined;
  if (!load || siteIconPending.has(key)) return undefined;
  siteIconPending.add(key);
  const headers = new Headers();
  if (connection.token.trim())
    headers.set("Authorization", `Bearer ${connection.token.trim()}`);
  void Promise.resolve()
    .then(() =>
      fetch(
        buildUrl(
          connection,
          `/yunshu/icons/site/${encodeURIComponent(domain)}`,
        ),
        {
          headers,
        },
      ),
    )
    .then((response) => {
      if (!response.ok) throw new Error("Icon unavailable");
      return response.blob();
    })
    .then((blob) => URL.createObjectURL(blob))
    .catch(() => "")
    .then((url) => {
      siteIconPending.delete(key);
      if (siteIcons.size >= SITE_ICON_CAP) {
        const oldest = siteIcons.keys().next().value;
        if (oldest !== undefined) {
          const old = siteIcons.get(oldest);
          if (old) {
            URL.revokeObjectURL(old);
            for (const [address, held] of heldPictures)
              if (held === old) heldPictures.delete(address);
          }
          siteIcons.delete(oldest);
        }
      }
      siteIcons.set(key, url);
      if (url) heldPictures.set(siteAddress(connection, domain), url);
      notifySiteIcons();
    });
  return undefined;
}

/** Subscribe the calling component to site icon loads; returns the lookup for a domain. */
export function useSiteIcons(): (domain: string) => string | undefined {
  const connection = useContext(IconConnection);
  const requested = useRef(new Set<string>());
  const wanted = new Map<string, string>();
  useEffect(() => {
    for (const [key, domain] of wanted) {
      if (requested.current.has(key)) continue;
      requested.current.add(key);
      siteIconFor(connection, domain, true);
    }
  });
  useSyncExternalStore(
    (listener) => {
      siteIconListeners.add(listener);
      return () => void siteIconListeners.delete(listener);
    },
    () => siteIconVersion,
  );
  return (domain) => {
    const key = JSON.stringify([
      connection?.baseUrl,
      connection?.token,
      domain,
    ]);
    wanted.set(key, domain);
    // More visible sites than the cache holds must settle on the fallback for the evicted ones, not fetch each other
    // out forever. Each mounted reader asks once; remounting it may try an evicted site again.
    // Loads start after a committed render: a suspended first render may be discarded along with its request ledger.
    return siteIconFor(connection, domain, false);
  };
}
