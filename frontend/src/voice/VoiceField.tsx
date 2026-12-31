/**
 * A voice as it is chosen everywhere: closed, a quiet row (name, what it is, a button that plays it, "Change"); open, a
 * sheet of cards to compare by ear. A voice is judged by how it sounds, so each card carries its sample.
 */
import {
  Button,
  ChoiceCard,
  IconButton,
  Picker,
  SearchInput,
  Segmented,
  Sheet,
  Spinner,
} from "@yuhuanowo/yunui";
import { Waveform } from "@yuhuanowo/yunui/patterns";
import { AudioLines, Check, Play, Square } from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import type { Connection } from "../api";
import { t, useLocale } from "../i18n/index.ts";
import { currentCall, subscribe } from "../live/call.ts";
import { modelLabel } from "../ui";
import {
  BARS,
  currentSample,
  drawingOf,
  playSample,
  sampleKey,
  stopSample,
  subscribeSample,
  type Sample,
  type SampleRequest,
} from "./preview.ts";
import {
  chosen,
  grouped,
  languageName,
  LONG,
  matches,
  sampleLanguage,
  type Voice,
} from "./voices.ts";
import { voiceLine, voiceNote, voiceSummary, voiceTitle } from "./words.ts";

/** The drawing of a voice that is not sounding: one quiet shape for all, nothing made up about any of them. */
const QUIET = Array.from(
  { length: BARS },
  (_, i) => 0.12 + 0.1 * Math.abs(Math.sin(i / 2.6)),
);

/** Where one voice's sample stands, and the press that plays or stops it. */
function useSampleOf(
  connection: Connection,
  model: string,
  v: Voice | undefined,
) {
  const locale = useLocale();
  const sample = useSyncExternalStore(subscribeSample, currentSample);
  const talking = !!useSyncExternalStore(subscribe, currentCall);
  if (!v || !model || !v.preview) return null;
  const request: SampleRequest = {
    model,
    voice: v.id,
    language: sampleLanguage(v, locale),
  };
  const state: Sample | null =
    sample.key === sampleKey(request) ? sample : null;
  return {
    state,
    talking,
    // a sample made before keeps its own shape at rest
    drawing: drawingOf(sampleKey(request)),
    sounding: state?.status === "playing" || state?.status === "loading",
    press: (load = false) => void playSample(connection, request, load),
  };
}
type Playing = NonNullable<ReturnType<typeof useSampleOf>>;

/** Why there is no sound, or the question before a model is loaded. */
function Said({ model, of }: { model: string; of: Playing }) {
  const locale = useLocale();
  const { state, talking } = of;
  return (
    <div role="status" className="text-2xs w-full">
      {state?.status === "loading" && (
        <span className="sr-only">{t("studio.voice.making")}</span>
      )}
      {talking && (
        <p className="text-muted-foreground m-0">{t("studio.voice.live")}</p>
      )}
      {state?.status === "failed" && (
        <p className="text-error m-0" data-testid="voice-failed">
          {state.code === "live_talk_running"
            ? t("studio.voice.live")
            : t("studio.voice.failed", { reason: state.reason })}
        </p>
      )}
      {state?.status === "ask" && (
        <div
          className="flex flex-col items-start gap-1"
          data-testid="voice-ask"
        >
          <p className="m-0">
            {t("studio.voice.askLoad", {
              model: modelLabel(model),
              gb: (state.bytes / 1024 ** 3).toFixed(1),
            })}
            {state.unload.length > 0 &&
              ` ${t("studio.voice.askUnload", {
                models: new Intl.ListFormat(locale).format(
                  state.unload.map(modelLabel),
                ),
              })}`}
          </p>
          <Button size="sm" variant="outline" onClick={() => of.press(true)}>
            {t("studio.voice.load")}
          </Button>
        </div>
      )}
    </div>
  );
}

const playIcon = (of: Playing): ReactNode =>
  of.state?.status === "loading" ? (
    <Spinner size="sm" />
  ) : of.sounding ? (
    <Square />
  ) : (
    <Play />
  );

function Card({
  connection,
  model,
  v,
  picked,
  onPick,
}: {
  connection: Connection;
  model: string;
  v: Voice;
  picked: boolean;
  onPick: () => void;
}) {
  const locale = useLocale();
  const of = useSampleOf(connection, model, v);
  const name = voiceTitle(v);
  const playing = of?.state?.status === "playing" ? of.state : null;
  return (
    <ChoiceCard
      data-voice={v.id}
      selected={picked}
      onClick={onPick}
      className="h-full"
      title={
        // the tick stays where the card's outline does not (under the pointer)
        <span className="flex items-center justify-between gap-2">
          <span className="min-w-0 truncate">{name}</span>
          {picked && <Check size={14} aria-hidden className="shrink-0" />}
        </span>
      }
      description={
        <span title={voiceNote(v, locale)}>{voiceLine(v, locale)}</span>
      }
      media={
        <span aria-hidden className="bg-muted flex h-14 items-center px-3">
          <Waveform
            className="pointer-events-none w-full"
            height={28}
            peaks={playing?.peaks ?? of?.drawing ?? QUIET}
            progress={playing?.progress ?? 0}
          />
        </span>
      }
      action={
        of && (
          <div className="flex w-full flex-col items-start gap-1.5">
            <Button
              size="sm"
              variant={of.sounding ? "primary" : "secondary"}
              className="rounded-full"
              data-play={v.id}
              aria-pressed={of.sounding}
              aria-label={t(
                of.sounding ? "studio.voice.stop" : "studio.voice.play",
                { name },
              )}
              disabled={of.talking}
              onClick={() => of.press()}
            >
              <span className="flex items-center gap-1.5 [&_svg]:size-3">
                {playIcon(of)}
                {of.state?.status === "loading"
                  ? t("studio.voice.makingShort")
                  : of.sounding
                    ? t("studio.voice.stopShort")
                    : t("studio.voice.playShort")}
              </span>
            </Button>
            <Said model={model} of={of} />
          </div>
        )
      }
    />
  );
}

function VoiceSheet({
  connection,
  model,
  voices,
  value,
  onChange,
  open,
  onClose,
}: {
  connection: Connection;
  model: string;
  voices: readonly Voice[];
  value: string;
  onChange: (id: string) => void;
  open: boolean;
  onClose: () => void;
}) {
  const locale = useLocale();
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const all = voices;
  const current = chosen(voices, value);
  const long = all.length > LONG;
  const groups = grouped(all, locale);
  const languages = groups.filter((g) => g.key !== "custom");
  const heading = (key: string) =>
    key === "custom"
      ? t("studio.voice.yours")
      : key === "multi"
        ? t("studio.voice.multi")
        : key === "other"
          ? t("studio.voice.other")
          : languageName(key, locale);
  // it opens on the chosen voice's language, else the page's; the person's choice of language after that
  const first = (
    languages.find(
      (g) => current && g.voices.some((v) => v.id === current.id),
    ) ??
    languages.find((g) => g.key.split("-")[0] === locale.split("-")[0]) ??
    languages[0]
  )?.key;
  const language = picked ?? first ?? "";
  const filtered = long && languages.length > 1;
  // a search looks through every language
  const shown = groups
    .filter(
      (g) => !filtered || !!query || g.key === "custom" || g.key === language,
    )
    .map((g) => ({
      ...g,
      voices: g.voices.filter((v) =>
        matches(
          v,
          query,
          `${voiceTitle(v)} ${voiceLine(v, locale)} ${heading(g.key)}`,
        ),
      ),
    }))
    .filter((g) => g.voices.length);
  const body = useRef<HTMLDivElement>(null);
  // the chosen card is in view when the sheet opens
  useEffect(() => {
    if (!open) return setPicked(null);
    const wait = setTimeout(
      () =>
        body.current
          ?.querySelector('[aria-pressed="true"][data-voice]')
          ?.scrollIntoView({ block: "center" }),
      320,
    );
    return () => clearTimeout(wait);
  }, [open]);
  const options = languages.map((g) => ({
    value: g.key,
    label: heading(g.key),
  }));
  return (
    <Sheet
      open={open}
      onClose={onClose}
      title={t("studio.voice.choose")}
      closeLabel={t("studio.voice.close")}
      className="sm:w-[min(30rem,calc(100vw-1.5rem))] sm:max-w-none"
      footer={
        <Button className="w-full" onClick={onClose}>
          {t("studio.voice.done")}
        </Button>
      }
    >
      {/* the sheet pads its body: nothing here adds to it, so edges line up with the title and the button */}
      <div
        ref={body}
        className="flex flex-col gap-3 py-1"
        data-testid="voice-sheet"
      >
        {long && (
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <div className="min-w-0 flex-1">
              <SearchInput
                value={query}
                onChange={setQuery}
                placeholder={t("studio.voice.search")}
                aria-label={t("studio.voice.search")}
                clearLabel={t("studio.voice.clearSearch")}
              />
            </div>
            {filtered &&
              (options.length <= 5 ? (
                <Segmented
                  aria-label={t("studio.voice.language")}
                  value={language}
                  onChange={setPicked}
                  options={options}
                  fillOnPhone
                />
              ) : (
                <Picker
                  className="sm:w-44"
                  aria-label={t("studio.voice.language")}
                  value={language}
                  onChange={(v: string) => setPicked(v)}
                  options={options}
                  searchable={false}
                  panelWidth="anchor"
                />
              ))}
          </div>
        )}
        {shown.map((g) => (
          <section key={g.key} className="flex flex-col gap-2">
            <h3 className="text-muted-foreground m-0 text-xs font-medium">
              {heading(g.key)}
            </h3>
            <div
              role="group"
              aria-label={heading(g.key)}
              className="grid grid-cols-1 gap-2 min-[360px]:grid-cols-2"
            >
              {g.voices.map((v) => (
                <Card
                  key={v.id}
                  connection={connection}
                  model={model}
                  v={v}
                  picked={current?.id === v.id}
                  onPick={() => onChange(v.id)}
                />
              ))}
            </div>
          </section>
        ))}
        {!shown.length && (
          <p className="text-muted-foreground text-ui m-0 py-4 text-center">
            {t(all.length ? "studio.voice.noMatch" : "studio.voice.noneNamed")}
          </p>
        )}
      </div>
    </Sheet>
  );
}

interface Choice {
  connection: Connection;
  /** The model that speaks; "" leaves the samples off. */
  model: string;
  voices: readonly Voice[];
  value: string;
  onChange: (id: string) => void;
}

/** The closed row and the sheet it opens. */
export function VoiceField({
  label,
  className = "",
  side = "end",
  ...choice
}: Choice & {
  /** Accessible name of the voice's place. */
  label: string;
  className?: string;
  /** "end" in a settings row, where the words stand against the buttons; "start" in a form. */
  side?: "start" | "end";
}) {
  const { connection, model, voices, value } = choice;
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const current = chosen(voices, value);
  const of = useSampleOf(connection, model, current);
  // a name the list does not have is one the engine maps: it is shown as it is
  const title = current
    ? voiceTitle(current)
    : value.slice(0, 1).toUpperCase() + value.slice(1);
  const line = current ? voiceSummary(current, locale) : "";
  useEffect(() => stopSample, [model]);
  return (
    <div
      className={`flex min-w-0 flex-col gap-1 ${side === "end" ? "items-end" : "items-start"} ${className}`}
    >
      <div
        role="group"
        aria-label={label}
        className="flex w-full min-w-0 items-center justify-end gap-2"
      >
        <span
          className={`min-w-0 flex-1 text-left ${side === "end" ? "@md:flex-initial @md:text-right" : ""}`}
        >
          <span className="text-ui block truncate font-medium">
            {title || t("studio.voice.none")}
          </span>
          {line && (
            <span
              className="text-muted-foreground block truncate text-xs"
              title={current ? voiceNote(current, locale) : undefined}
            >
              {line}
            </span>
          )}
        </span>
        {of && !open && (
          <IconButton
            size="sm"
            className={`shrink-0 rounded-full ${of.sounding ? "bg-foreground! text-background!" : "bg-muted"}`}
            aria-pressed={of.sounding}
            label={t(of.sounding ? "studio.voice.stop" : "studio.voice.play", {
              name: title,
            })}
            disabled={of.talking}
            icon={playIcon(of)}
            onClick={() => of.press()}
          />
        )}
        <Button
          size="sm"
          variant="secondary"
          className="shrink-0"
          aria-haspopup="dialog"
          onClick={() => {
            stopSample();
            setOpen(true);
          }}
          data-testid="voice-change"
        >
          {t("studio.voice.change")}
        </Button>
      </div>
      {of && !open && <Said model={model} of={of} />}
      <VoiceSheet
        {...choice}
        open={open}
        onClose={() => {
          stopSample();
          setOpen(false);
        }}
      />
    </div>
  );
}

/** Beside a composer's tool chip: a small button that opens the same sheet. */
export function VoiceButton(choice: Choice & { label: string }) {
  const [open, setOpen] = useState(false);
  const current = chosen(choice.voices, choice.value);
  const name = `${choice.label}: ${current ? voiceTitle(current) : choice.value}`;
  return (
    <>
      <IconButton
        size="sm"
        className="bg-selected text-foreground shrink-0 rounded-full"
        label={name}
        aria-haspopup="dialog"
        icon={<AudioLines />}
        onClick={() => setOpen(true)}
        data-testid="voice-change"
      />
      <VoiceSheet
        connection={choice.connection}
        model={choice.model}
        voices={choice.voices}
        value={choice.value}
        onChange={choice.onChange}
        open={open}
        onClose={() => {
          stopSample();
          setOpen(false);
        }}
      />
    </>
  );
}
