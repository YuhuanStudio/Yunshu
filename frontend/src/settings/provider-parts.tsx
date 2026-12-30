import { IconTile } from "@yuhuanowo/yunui";
import { Plug, Server } from "lucide-react";
import { t } from "../i18n/index.ts";
import LocalProviderIcon from "../LocalProviderIcon";
import { serviceOf, type Format, type Kind } from "./catalog";

export const KINDS: Kind[] = ["gateway", "cloud", "self"];
export const FORMATS: Format[] = ["chat", "responses", "anthropic"];
export const PATHS: Record<string, string> = {
  chat: "/chat/completions",
  responses: "/responses",
  anthropic: "/messages",
};
const NO_ICON: Record<string, typeof Server> = {
  llamacpp: Server,
  sglang: Server,
  custom: Plug,
};

export const serviceName = (id: string) =>
  serviceOf(id).name || t("work.settings.cloud.custom");

export const keyLabels = () => ({
  show: t("providers.cloud.keyShow"),
  hide: t("providers.cloud.keyHide"),
});

export function Logo({ id, size }: { id: string; size: number }) {
  const Glyph = NO_ICON[id];
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      {Glyph ? (
        <IconTile size={size}>
          <Glyph />
        </IconTile>
      ) : (
        <LocalProviderIcon id={id} size={size} />
      )}
    </span>
  );
}

export function addressParts(url: string) {
  try {
    const u = new URL(url);
    return { host: u.hostname, port: u.port };
  } catch {
    return { host: "", port: "" };
  }
}

/** `url` with another host and port; what is not a host and a port is left unfit to be kept. */
export function joinAddress(url: string, host: string, port: string) {
  const at = host.trim();
  if (!at) return "";
  if (!/^([\w.-]+|\[[\da-fA-F:]+\])$/.test(at) || !/^\d{0,5}$/.test(port))
    return "invalid";
  let base = { protocol: "http:", pathname: "/v1" };
  try {
    base = new URL(url);
  } catch {
    /* an address not yet kept: the usual path */
  }
  const path = base.pathname.replace(/\/+$/, "");
  return `${base.protocol}//${at}${port ? `:${port}` : ""}${path}`;
}
