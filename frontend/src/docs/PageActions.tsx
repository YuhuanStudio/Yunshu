import { Button, CopyButton } from "@yuhuanowo/yunui";
import { ViewOptions } from "@yuhuanowo/yunui/patterns";
import { useState } from "react";
import { ExternalLink } from "lucide-react";
import { t, useLocale } from "../i18n";
import { copyText } from "../secure-context.ts";

export function PageActions({ slug }: { slug: string }) {
  const locale = useLocale();
  const [error, setError] = useState("");
  const markdown = `${location.origin}/console/docs-assets/${locale}/${slug}.md`;
  const prompt = encodeURIComponent(
    `Read ${markdown} and help me understand this Yunshu documentation. Source page: ${location.href}`,
  );
  return (
    <div className="not-prose flex flex-wrap items-center gap-2 text-xs">
      <CopyButton
        value={async () => {
          setError("");
          try {
            const res = await fetch(markdown);
            if (!res.ok) throw new Error(String(res.status));
            await copyText(await res.text());
          } catch (e) {
            setError(t("docs.actions.failed"));
            throw e;
          }
        }}
        labels={{
          copy: t("docs.actions.copy"),
          copied: t("docs.actions.copied"),
          failed: t("docs.actions.failed"),
        }}
      />
      <ViewOptions
        markdownUrl={markdown}
        labels={{
          markdown: "Markdown",
          markdownTitle: t("docs.actions.view"),
        }}
      />
      <Button asChild variant="ghost" size="xs">
        <a
          href={`https://chatgpt.com/?q=${prompt}`}
          target="_blank"
          rel="noreferrer"
        >
          {t("docs.actions.chatgpt")} <ExternalLink size={12} />
        </a>
      </Button>
      <Button asChild variant="ghost" size="xs">
        <a
          href={`https://claude.ai/new?q=${prompt}`}
          target="_blank"
          rel="noreferrer"
        >
          {t("docs.actions.claude")} <ExternalLink size={12} />
        </a>
      </Button>
      {error && <span role="alert">{error}</span>}
    </div>
  );
}
