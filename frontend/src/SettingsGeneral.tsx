import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { Suspense, useSyncExternalStore } from "react";
import { Switch } from "@yuhuanowo/yunui";
import { SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { Bot, Folder, Image, NotebookPen, Users } from "lucide-react";
import { loadWorkMessages, t, tr, useLocale } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page";
import { getLook, setLook, subscribeLook } from "./look.ts";

// General and About carry their own words (the providers namespace), loaded with them.
const worded = <T,>(part: Promise<T>) =>
  Promise.all([part, loadWorkMessages("providers")]).then(([m]) => m);
const General = lazyPart(() => worded(import("./settings/General")));
const About = lazyPart(() => worded(import("./settings/About")));

export const PLACE_IDS = [
  "studio",
  "projects",
  "agent",
  "groups",
  "notes",
] as const;

const GLYPH = {
  studio: Image,
  projects: Folder,
  agent: Bot,
  groups: Users,
  notes: NotebookPen,
};

function Features() {
  const { hidden } = useSyncExternalStore(subscribeLook, getLook);
  return (
    <SettingsGroup title={t("work.features.title")}>
      <RecordList className="-mx-3 my-1">
        <p className="m-0 border-b border-hairline py-3 text-xs text-muted-foreground">
          {t("work.features.description")}
        </p>
        {PLACE_IDS.map((id) => {
          const Glyph = GLYPH[id];
          return (
            <RecordRow
              key={id}
              icon={<Glyph />}
              title={tr(`shell.page.${id}`)}
              // i18n-keys: work.features.
              description={tr(`work.features.${id}`)}
              actions={
                <Switch
                  label={tr(`shell.page.${id}`)}
                  checked={!hidden.includes(id)}
                  onCheckedChange={(on) =>
                    setLook({
                      hidden: on
                        ? hidden.filter((x) => x !== id)
                        : [...hidden, id],
                    })
                  }
                />
              }
            />
          );
        })}
      </RecordList>
    </SettingsGroup>
  );
}

export default function SettingsGeneral({
  section,
  version,
}: {
  section: "general" | "features" | "about";
  version: string | null;
}) {
  useLocale();
  if (section === "features") return <Features />;
  return (
    <Suspense fallback={null}>
      {section === "general" ? <General /> : <About version={version} />}
    </Suspense>
  );
}
