import { NavTabs } from "@yuhuanowo/yunui";
import { memo, Suspense, useState } from "react";
import type { Connection } from "./api";
import { loadWorkMessages, t, useLocale } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page";
import type { Engine } from "./ui";

const Speech = lazyPart(() =>
  import("./studio/SpeechSection").then((m) => ({ default: m.SpeechSection })),
);
const Transcribe = lazyPart(() =>
  import("./studio/TranscribeSection").then((m) => ({
    default: m.TranscribeSection,
  })),
);
const Read = lazyPart(() =>
  import("./studio/ReadSection").then((m) => ({ default: m.ReadSection })),
);
const Video = lazyPart(() =>
  import("./studio/VideoSection").then((m) => ({ default: m.VideoSection })),
);
const Voice = lazyPart(() =>
  import("./studio/VoiceSection").then((m) => ({ default: m.VoiceSection })),
);
const Search = lazyPart(() =>
  import("./studio/SearchSection").then((m) => ({ default: m.SearchSection })),
);
const Image = lazyPart(() =>
  import("./studio/ImageSection").then((m) => ({ default: m.ImageSection })),
);

/** The Studio's sections, in order; each is one modality with its own full flow. */
export const STUDIO_SECTIONS = [
  "image",
  "video",
  "speech",
  "transcribe",
  "read",
  "voice",
  "search",
  "works",
] as const;
export type StudioSection = (typeof STUDIO_SECTIONS)[number];

const Works = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./studio/WorksSection"),
    loadWorkMessages("works"),
  ]);
  return { default: module.WorksSection };
});

const SECTIONS = {
  works: Works,
  image: Image,
  video: Video,
  speech: Speech,
  transcribe: Transcribe,
  read: Read,
  voice: Voice,
  search: Search,
};

const sectionOf = (sub: string | null): StudioSection =>
  (STUDIO_SECTIONS as readonly string[]).includes(sub ?? "")
    ? (sub as StudioSection)
    : "image";

/** Generation interfaces for every modality the engine serves, beside the chat Playground. */
type StudioProps = {
  /** False while another page is shown: opened sections stay mounted so their runs go on. */
  visible: boolean;
  connection: Connection;
  engine: Engine;
  sub: string | null;
  navigate: (page: string, id?: string | null) => void;
};
/** A hidden Studio is not re-rendered by the engine polls; its own runs still update it. */
export const Studio = memo(
  StudioPage,
  (before, after) => !before.visible && !after.visible,
);
function StudioPage({
  visible,
  connection,
  engine,
  sub,
  navigate,
}: StudioProps) {
  useLocale();
  const section = sectionOf(sub);
  const [seen] = useState(() => new Set<StudioSection>());
  seen.add(section);
  return (
    <div data-testid="studio" className="@container/studio space-y-4">
      {/* the title bar names the page; the heading is for a screen reader */}
      <h1 className="sr-only">{t("shell.page.studio")}</h1>
      <NavTabs
        ariaLabel={t("studio.sections")}
        activeKey={section}
        onChange={(key) => navigate("studio", key)}
        tabs={STUDIO_SECTIONS.map((key) => ({
          key,
          // i18n-keys: studio.section.
          label: t(`studio.section.${key}`),
        }))}
      />
      {/* A section once opened stays mounted, so a run goes on while another tab is read. The voice call
          is the exception: it holds the microphone, and leaving it hangs up. */}
      {STUDIO_SECTIONS.filter((key) =>
        key === "voice"
          ? visible && key === section
          : key === section || seen.has(key),
      ).map((key) => {
        const Section = SECTIONS[key];
        return (
          <div key={key} hidden={key !== section}>
            <Suspense
              fallback={<div className="min-h-[28rem]" aria-hidden="true" />}
            >
              <Section
                connection={connection}
                engine={engine}
                visible={visible && key === section}
              />
            </Suspense>
          </div>
        );
      })}
    </div>
  );
}
