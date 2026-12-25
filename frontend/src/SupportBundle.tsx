import { AdminKeyButton } from "./AdminKeyButton";
import { useState } from "react";
import { Button } from "@yuhuanowo/yunui";
import { SettingRow } from "@yuhuanowo/yunui/patterns";
import { Check, Copy, Download, LifeBuoy } from "lucide-react";
import { ApiError, type Connection } from "./api";
import { downloadBundle } from "./admin-logs-api";
import { copyText } from "./secure-context.ts";
import { t, useLocale } from "./i18n/index.ts";
import { SectionCard } from "./ui";

/** What an export holds, what is masked in it and what is never there. */
function Contents({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="mt-2 grid max-w-3xl grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
      {rows.map(([label, text]) => (
        <div key={label} className="contents">
          <dt>{label}</dt>
          <dd className="break-words text-foreground">{text}</dd>
        </div>
      ))}
    </dl>
  );
}

/**
 * The two ways to hand diagnostics to somebody else, each with what it contains. The engine bundle is
 * described from its fixed specification (the engine has no manifest route), the page copy from the
 * endpoints this page read.
 */
export function SupportBundle({
  connection,
  endpoints,
  loading,
  pageData,
}: {
  connection: Connection;
  endpoints: string[];
  loading: boolean;
  /** The text of the page copy. */
  pageData: () => string;
}) {
  useLocale();
  const [open, setOpen] = useState(false),
    [copied, setCopied] = useState<"idle" | "done" | "failed">("idle"),
    [bundle, setBundle] = useState<{
      state: "idle" | "busy" | "done" | "missing" | "denied" | "failed";
      name?: string;
    }>({ state: "idle" });
  async function download() {
    setBundle({ state: "busy" });
    try {
      setBundle({ state: "done", name: await downloadBundle(connection) });
    } catch (e) {
      const code = e instanceof ApiError ? e.status : undefined;
      setBundle({
        state:
          code === 404 || code === 405
            ? "missing"
            : code === 401 || code === 403
              ? "denied"
              : "failed",
      });
    }
  }
  async function copy() {
    try {
      await copyText(pageData());
      setCopied("done");
    } catch {
      setCopied("failed");
    }
    setTimeout(() => setCopied("idle"), 2500);
  }
  return (
    <SectionCard
      icon={LifeBuoy}
      title={t("diagnostics.preview.title")}
      description={t("diagnostics.preview.desc")}
      bodyClassName="px-4 pb-1"
      data-testid="bundle-preview"
      action={
        <Button
          size="sm"
          variant="ghost"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {t("diagnostics.preview.toggle")}
        </Button>
      }
    >
      <div data-bundle="engine">
        <SettingRow
          title={t("diagnostics.preview.engine")}
          description={
            <>
              {bundle.state === "idle" || bundle.state === "busy" ? (
                t("diagnostics.preview.engine.note")
              ) : (
                <span
                  role="status"
                  data-testid="bundle-note"
                  className={bundle.state === "done" ? "" : "text-warning"}
                >
                  {/* i18n-keys: diagnostics.bundle. */}
                  {bundle.state === "done"
                    ? t("diagnostics.bundle.done", { name: bundle.name ?? "" })
                    : t(`diagnostics.bundle.${bundle.state}`)}
                </span>
              )}
              {bundle.state === "denied" && (
                <AdminKeyButton baseUrl={connection.baseUrl} />
              )}
              {open && (
                <Contents
                  rows={[
                    [
                      t("diagnostics.preview.included"),
                      t("diagnostics.preview.engine.included"),
                    ],
                    [
                      t("diagnostics.preview.redacted"),
                      t("diagnostics.preview.engine.redacted"),
                    ],
                    [
                      t("diagnostics.preview.excluded"),
                      t("diagnostics.preview.engine.excluded"),
                    ],
                  ]}
                />
              )}
            </>
          }
          control={
            <Button
              size="sm"
              variant="secondary"
              disabled={bundle.state === "busy"}
              onClick={() => void download()}
            >
              <Download size={13} />
              {t(
                bundle.state === "busy"
                  ? "diagnostics.action.bundling"
                  : "diagnostics.action.bundle",
              )}
            </Button>
          }
          divider={false}
        />
      </div>
      <div data-bundle="page">
        <SettingRow
          title={t("diagnostics.preview.page")}
          description={
            <>
              {t("diagnostics.preview.page.note")}
              {open && (
                <Contents
                  rows={[
                    [
                      t("diagnostics.preview.included"),
                      t("diagnostics.preview.page.included", {
                        endpoints: endpoints.join(", ") || "—",
                      }),
                    ],
                    [
                      t("diagnostics.preview.redacted"),
                      t("diagnostics.preview.page.redacted"),
                    ],
                    [
                      t("diagnostics.preview.excluded"),
                      t("diagnostics.preview.page.excluded"),
                    ],
                  ]}
                />
              )}
            </>
          }
          control={
            <Button
              size="sm"
              variant="secondary"
              disabled={loading}
              onClick={() => void copy()}
            >
              {copied === "done" ? <Check size={13} /> : <Copy size={13} />}
              {t(
                copied === "done"
                  ? "diagnostics.action.copied"
                  : copied === "failed"
                    ? "diagnostics.action.copyFailed"
                    : "diagnostics.action.copy",
              )}
            </Button>
          }
          divider={false}
        />
      </div>
    </SectionCard>
  );
}
