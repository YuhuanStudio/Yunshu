import { useContext, useState } from "react";
import { Badge, Button, toast } from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { ArrowUpRight, Download, RefreshCw } from "lucide-react";
import { downloadBundle } from "../admin-logs-api";
import { BrandMark } from "../BrandMark";
import { t, useLocale } from "../i18n/index.ts";
import { SettingsEngine } from "./live";
import { checkUpdate, type UpdateResult } from "./update-check.ts";

const REPO = "https://github.com/YuhuanStudio/Yunshu";

export default function About({ version }: { version: string | null }) {
  useLocale();
  const connection = useContext(SettingsEngine)?.connection;
  const [busy, setBusy] = useState(false);
  const [update, setUpdate] = useState<UpdateResult | "checking" | null>(null);
  const check = async () => {
    setUpdate("checking");
    setUpdate(await checkUpdate(REPO, version ?? ""));
  };
  const bundle = async () => {
    if (!connection) return;
    setBusy(true);
    try {
      toast.success(
        t("providers.about.bundleSaved", {
          name: await downloadBundle(connection),
        }),
      );
    } catch {
      toast.error(t("providers.about.bundleFailed"));
    } finally {
      setBusy(false);
    }
  };
  const link = (label: string, href: string) => (
    <SettingRow
      title={label}
      control={
        <Button variant="link" size="xs" asChild>
          <a
            href={href}
            target="_blank"
            rel="noreferrer"
            title={t("work.about.open")}
          >
            <span className="font-mono">
              {href.replace("https://github.com/", "")}
            </span>
            <ArrowUpRight size={12} />
          </a>
        </Button>
      }
    />
  );
  return (
    <div id="settings-about" className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center gap-5 py-2">
        <span aria-hidden="true" className="shrink-0">
          <BrandMark size={96} />
        </span>
        <div className="flex min-w-0 flex-col items-start gap-2">
          <div>
            <h3 className="m-0 text-xl font-semibold">
              {t("shell.brand.name")}
            </h3>
            <p className="m-0 text-sm text-muted-foreground">
              {t("work.about.tagline")}
            </p>
          </div>
          <Badge className="font-mono">
            {version
              ? `${t("work.about.version")} ${version}`
              : t("providers.about.noVersion")}
          </Badge>
          <div className="flex flex-wrap gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={update === "checking"}
              onClick={() => void check()}
            >
              <RefreshCw size={14} />
              {t("providers.about.update")}
            </Button>
            <Button size="sm" variant="ghost" className="-ml-3" asChild>
              <a href={`${REPO}/releases`} target="_blank" rel="noreferrer">
                {t("providers.about.releases")}
                <ArrowUpRight size={14} />
              </a>
            </Button>
          </div>
          <p role="status" className="m-0 text-xs text-muted-foreground">
            {update === "checking" ? (
              t("providers.about.checking")
            ) : update?.kind === "current" ? (
              t("providers.about.current")
            ) : update?.kind === "newer" ? (
              <a
                className="underline"
                href={update.url}
                target="_blank"
                rel="noreferrer"
              >
                {t("providers.about.newer", { version: update.latest })}
              </a>
            ) : update?.kind === "none" ? (
              t("providers.about.noRelease")
            ) : update?.kind === "failed" ? (
              t("providers.about.checkFailed")
            ) : null}
          </p>
        </div>
      </div>
      <SettingsGroup title={t("providers.about.info")}>
        <SettingRow
          title={t("work.about.licence")}
          control={<span className="font-mono text-xs">Apache-2.0</span>} // i18n-ignore
        />
        {link(t("work.about.source"), REPO)}
        {link(t("work.about.issue"), `${REPO}/issues`)}
        {connection && (
          <>
            <SettingRow
              title={t("providers.about.engine")}
              control={
                <span className="font-mono text-xs break-all">
                  {connection.baseUrl || location.origin}
                </span>
              }
            />
            <SettingRow
              title={t("providers.about.logs")}
              description={t("providers.about.logsHelp")}
              control={
                <Button size="sm" variant="ghost" asChild>
                  <a href="#/logs">{t("work.about.open")}</a>
                </Button>
              }
            />
            <SettingRow
              title={t("providers.about.bundle")}
              description={t("providers.about.bundleHelp")}
              control={
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={busy}
                  onClick={() => void bundle()}
                >
                  <Download size={14} />
                  {t("providers.about.download")}
                </Button>
              }
            />
          </>
        )}
      </SettingsGroup>
    </div>
  );
}
