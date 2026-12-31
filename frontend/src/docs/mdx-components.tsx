import { lazyPart } from "../lazy-page";
import {
  Button,
  CalloutBlock,
  CopyButton,
  Badge,
  Card,
} from "@yuhuanowo/yunui";
import { Link2 } from "lucide-react";
import { t } from "../i18n";
import { type ComponentProps, type ReactNode } from "react";
import defaults from "fumadocs-ui/mdx";
import { Tabs, Tab } from "fumadocs-ui/components/tabs";
/** The guides' `<Callout>` (their words for the kinds), drawn by YunUI's CalloutBlock. */
function Callout({
  type = "info",
  title,
  children,
}: {
  type?: "info" | "warn" | "error";
  title?: string;
  children: ReactNode;
}) {
  return (
    <CalloutBlock
      type={type === "warn" ? "warning" : type === "error" ? "caution" : "note"}
      title={title}
    >
      {children}
    </CalloutBlock>
  );
}
const Accordions = lazyPart(() =>
  import("fumadocs-ui/components/accordion").then((m) => ({
    default: m.Accordions,
  })),
);
const Accordion = lazyPart(() =>
  import("fumadocs-ui/components/accordion").then((m) => ({
    default: m.Accordion,
  })),
);
import { Steps, Step } from "fumadocs-ui/components/steps";
import { Cards, Card as FumaCard } from "fumadocs-ui/components/card";
import { TypeTable } from "fumadocs-ui/components/type-table";
import { Files, File, Folder } from "fumadocs-ui/components/files";
import { ImageZoom } from "fumadocs-ui/components/image-zoom";
import { Banner } from "fumadocs-ui/components/banner";
import { Mermaid } from "./Mermaid";
import { docHref, resolveDocLink } from "./data.ts";
import { copyText } from "../secure-context.ts";

const SUPPORT: Record<
  string,
  "success" | "warning" | "error" | "info" | "outline"
> = {
  supported: "success",
  partial: "warning",
  unsupported: "error",
  planned: "outline",
  extension: "info",
};

function Endpoint({
  method,
  path,
  children,
}: {
  method: string;
  path: string;
  children?: ReactNode;
}) {
  return (
    <Card className="my-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2">
        <Badge variant={method === "GET" ? "secondary" : "info"}>
          {method}
        </Badge>
        <code className="break-all font-mono text-sm">{path}</code>
        {children ? (
          <span className="text-sm text-muted-foreground">{children}</span>
        ) : null}
      </div>
    </Card>
  );
}

function Support({
  status,
  children,
}: {
  status: string;
  children?: ReactNode;
}) {
  return (
    <Badge className="align-middle" variant={SUPPORT[status] ?? "outline"}>
      {children}
    </Badge>
  );
}

const NotServed = ({ children }: { children?: ReactNode }) => (
  <span className="line-through decoration-muted-foreground/60">
    {children}
  </span>
);

/** Preserve authoring names used by existing and parallel content. */
export function mdxComponents(slug: string) {
  const heading =
    (Tag: "h1" | "h2" | "h3" | "h4" | "h5" | "h6") =>
    ({ id, children, ...props }: ComponentProps<"h2">) => (
      <Tag id={id} {...props} className="group/heading scroll-mt-6">
        <a className="no-underline" href={docHref(slug, id)}>
          {children}
        </a>
        {id && (
          <CopyButton
            iconOnly
            className="shrink-0 ml-1 opacity-0 group-hover/heading:opacity-100 focus-visible:opacity-100"
            value={() =>
              copyText(new URL(docHref(slug, id), location.href).href)
            }
            labels={{
              copy: t("docs.copyLink"),
              copied: t("common.copied"),
              failed: t("common.copyFailed"),
            }}
          />
        )}
      </Tag>
    );
  return {
    ...defaults,
    h1: heading("h2"),
    h2: heading("h2"),
    h3: heading("h3"),
    h4: heading("h4"),
    h5: heading("h5"),
    h6: heading("h6"),
    a: ({ href = "", ...props }: ComponentProps<"a">) => (
      <a href={resolveDocLink(href, slug) ?? href} {...props} />
    ),
    Card: ({ href, ...props }: ComponentProps<typeof FumaCard>) => (
      <FumaCard
        href={href ? (resolveDocLink(href, slug) ?? href) : undefined}
        {...props}
      />
    ),
    Endpoint: ({ method, path, children }: ComponentProps<typeof Endpoint>) => (
      <Endpoint method={method} path={path}>
        {children}
        {method !== "WS" && (
          <a
            className="ml-2 text-xs underline"
            href={
              docHref("api/reference") +
              "?operation=" +
              encodeURIComponent(method.toLowerCase() + " " + path)
            }
          >
            {t("docs.reference.link")}
          </a>
        )}
      </Endpoint>
    ),
    Support,
    NotServed,
    Callout,
    Tabs,
    Tab,
    Accordions,
    Accordion,
    Steps,
    Step,
    Cards,
    TypeTable,
    Files,
    File,
    Folder,
    ImageZoom,
    Banner,
    Mermaid,
    img: ImageZoom,
    SSE: ({ children }: { children?: ReactNode }) => (
      <Callout type="info" title={t("docs.sse")}>
        {children}
      </Callout>
    ),
  };
}
