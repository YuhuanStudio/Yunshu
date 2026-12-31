/** Where the console's live conversation is drawn: its code is fetched when the first call is started. */
import { Suspense, useSyncExternalStore } from "react";
import type { Connection } from "../api";
import { loadPlaygroundMessages, loadStudioMessages } from "../i18n/index.ts";
import { lazyPart } from "../lazy-page";
import type { Engine } from "../ui";
import { currentCall, endCall, subscribe } from "./call.ts";

const LiveCall = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./LiveCall"),
    loadStudioMessages(),
    loadPlaygroundMessages(),
  ]);
  return module;
});

export function CallHost({
  connection,
  engine,
  page,
}: {
  connection: Connection;
  engine: Engine;
  page: string;
}) {
  const call = useSyncExternalStore(subscribe, currentCall);
  if (!call) return null;
  return (
    <Suspense fallback={null}>
      <LiveCall
        connection={connection}
        engine={engine}
        prefer={call.prefer}
        system={call.system}
        context={call.context}
        autoStart
        active={page === call.page}
        onClose={endCall}
      />
    </Suspense>
  );
}
