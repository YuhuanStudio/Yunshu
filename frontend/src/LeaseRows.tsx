import { useEffect, useState } from "react";
import { requestJson, type Connection } from "./api";
import { bytesText } from "./byte-format";
import { MemoryStick } from "lucide-react";
import { SectionCard } from "./ui";
import { t } from "./i18n/index.ts";

type Lease = {
  id: string;
  label: string;
  state: string;
  bytes: number;
  used_bytes?: number | null;
  stopped?: boolean;
};

/** Memory lent to jobs outside the server (`/v1/yunshu/leases`). Only this Mac may ask: elsewhere,
 *  and on an older engine, nothing is shown. */
export function LeaseRows({ connection }: { connection: Connection }) {
  const [leases, setLeases] = useState<Lease[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    const poll = () =>
      requestJson<{ data?: Lease[] }>(connection, "/yunshu/leases", {
        signal: controller.signal,
      }).then(
        (body) => {
          setLeases(body.data ?? []);
          timer = window.setTimeout(poll, 5000);
        },
        () => setLeases([]),
      );
    void poll();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [connection]);
  if (!leases.length) return null;
  return (
    <SectionCard icon={MemoryStick} title={t("diagnostics.lease.title")}>
      <ul className="space-y-1 text-sm" data-testid="lease-rows">
        {leases.map((l) => (
          <li key={l.id} className="flex flex-wrap justify-between gap-x-3">
            <span className="min-w-0 break-words">
              {l.label}
              <span className="text-xs text-muted-foreground">
                {" · "}
                {l.stopped
                  ? t("diagnostics.lease.stopped")
                  : l.state === "revoking"
                    ? t("diagnostics.lease.revoking")
                    : l.state === "granted"
                      ? t("diagnostics.lease.granted")
                      : t("diagnostics.lease.waiting")}
              </span>
            </span>
            <span className="tabular-nums">
              {l.used_bytes != null ? `${bytesText(l.used_bytes)} / ` : ""}
              {bytesText(l.bytes)}
            </span>
          </li>
        ))}
      </ul>
    </SectionCard>
  );
}
