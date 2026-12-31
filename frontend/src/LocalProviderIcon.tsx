import { useEffect, useState } from "react";
import { ProviderIcon, getIconPath } from "@yuhuanowo/yunui/ai";
import { useCachedIcon } from "./icon-connection";

const icons = import.meta.glob<string>(
  "../node_modules/@yuhuanowo/yunui/icons/providers/*.{webp,png,jpeg}",
  { query: "?url", import: "default" },
);
const domains: Record<string, string> = {
  brave: "brave.com",
  tavily: "tavily.com",
  exa: "exa.ai",
  serper: "serper.dev",
  perplexity: "perplexity.ai",
  mojeek: "mojeek.com",
  marginalia: "marginalia-search.com",
  mwmbl: "mwmbl.org",
  ddg_html: "duckduckgo.com",
  wikipedia: "wikipedia.org",
  wttr_in: "wttr.in",
  google_news: "news.google.com",
};
export default function LocalProviderIcon({
  id,
  size = 28,
}: {
  id: string;
  size?: number;
}) {
  const path = getIconPath(id)?.replace(/^\/icons\/providers\//, "");
  const load = path
    ? icons[`../node_modules/@yuhuanowo/yunui/icons/providers/${path}`]
    : undefined;
  const [failed, setFailed] = useState(false);
  const fallback = useCachedIcon(
    "site",
    load && !failed ? null : (domains[id] ?? null),
  );
  const [bundled, setBundled] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setBundled(null);
    setFailed(false);
    void load?.().then(
      (url) => {
        if (live) setBundled(url);
      },
      () => {
        if (live) setFailed(true);
      },
    );
    return () => {
      live = false;
    };
  }, [load]);
  // Use an unknown id for the neutral fallback so YunUI never contacts its CDN.
  return (
    <span
      onErrorCapture={() => {
        if (bundled && !failed) setFailed(true);
      }}
    >
      <ProviderIcon
        provider=""
        iconUrl={failed ? fallback : (bundled ?? fallback)}
        size={size}
        rounded
      />
    </span>
  );
}
