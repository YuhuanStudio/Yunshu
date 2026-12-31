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
import { Play, Square } from "lucide-react";
import {
  useEffect,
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
  offered,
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
        <span className="sr-only">{t("common.voice.making")}</span>
      )}
      {talking && (
        <p className="text-muted-foreground m-0">{t("common.voice.live")}</p>
      )}
      {state?.status === "failed" && (
        <p className="text-error m-0" data-testid="voice-failed">
          {state.code === "live_talk_running"
            ? t("common.voice.live")
            : t("common.voice.failed", { reason: state.reason })}
        </p>
      )}
      {state?.status === "ask" && (
        <div
          className="flex flex-col items-start gap-1"
          data-testid="voice-ask"
        >
          <p className="m-0">
            {t("common.voice.askLoad", {
              model: modelLabel(model),
              gb: (state.bytes / 1024 ** 3).toFixed(1),
            })}
            {state.unload.length > 0 &&
              ` ${t("common.voice.askUnload", {
                models: new Intl.ListFormat(locale).format(
                  state.unload.map(modelLabel),
                ),
              })}`}
          </p>
          <Button size="sm" variant="outline" onClick={() => of.press(true)}>
            {t("common.voice.load")}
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
      title={name}
      description={
        <span title={voiceNote(v, locale)}>{voiceLine(v, locale)}</span>
      }
      media={
        <span aria-hidden className="bg-muted flex h-14 items-center px-3">
          <Waveform
            className="pointer-events-none w-full"
            height={28}
            peaks={playing?.peaks ?? QUIET}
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
                of.sounding ? "common.voice.stop" : "common.voice.play",
                { name },
              )}
              disabled={of.talking}
              onClick={() => of.press()}
            >
              <span className="flex items-center gap-1.5 [&_svg]:size-3">
                {playIcon(of)}
                {of.state?.status === "loading"
                  ? t("common.voice.makingShort")
                  : of.sounding
                    ? t("common.voice.stopShort")
                    : t("common.voice.playShort")}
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
  const all = offered(voices);
  const current = chosen(voices, value);
  const long = all.length > LONG;
  const groups = grouped(all, locale);
  const languages = groups.filter((g) => g.key !== "custom");
  const heading = (key: string) =>
    key === "custom"
      ? t("common.voice.yours")
      : key === "multi"
        ? t("common.voice.multi")
        : key === "other"
          ? t("common.voice.other")
          : languageName(key, locale);
  // the page's language first; the person's choice of language after that
  const first = (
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
  const options = languages.map((g) => ({
    value: g.key,
    label: heading(g.key),
  }));
  return (
    <Sheet
      open={open}
      onClose={onClose}
      title={t("common.voice.choose")}
      closeLabel={t("common.voice.close")}
      className="sm:w-[min(30rem,calc(100vw-1.5rem))] sm:max-w-none"
      footer={
        <Button className="w-full" onClick={onClose}>
          {t("common.voice.done")}
        </Button>
      }
    >
      <div className="flex flex-col gap-3 p-3" data-testid="voice-sheet">
        {long && (
          <SearchInput
            value={query}
            onChange={setQuery}
            placeholder={t("common.voice.search")}
            aria-label={t("common.voice.search")}
            clearLabel={t("common.voice.clearSearch")}
          />
        )}
        {filtered &&
          (options.length <= 5 ? (
            <Segmented
              aria-label={t("common.voice.language")}
              value={language}
              onChange={setPicked}
              options={options}
              fillOnPhone
            />
          ) : (
            <Picker
              aria-label={t("common.voice.language")}
              value={language}
              onChange={(v: string) => setPicked(v)}
              options={options}
              searchable={false}
              panelWidth="anchor"
            />
          ))}
        {shown.map((g) => (
          <section key={g.key} className="flex flex-col gap-2">
            <h3 className="text-muted-foreground m-0 px-1 text-xs font-medium">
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
            {t(all.length ? "common.voice.noMatch" : "common.voice.noneNamed")}
          </p>
        )}
      </div>
    </Sheet>
  );
}

/** The closed row and the sheet it opens. */
export function VoiceField({
  connection,
  model,
  voices,
  value,
  onChange,
  label,
  className = "",
}: {
  connection: Connection;
  /** The model that speaks; "" leaves the samples off. */
  model: string;
  voices: readonly Voice[];
  value: string;
  onChange: (id: string) => void;
  /** Accessible name of the voice's place. */
  label: string;
  className?: string;
}) {
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const current = chosen(voices, value);
  const of = useSampleOf(connection, model, current);
  // a name the list does not have is one the engine maps (an OpenAI name): it is shown as it is
  const title = current
    ? voiceTitle(current)
    : value.slice(0, 1).toUpperCase() + value.slice(1);
  const line = current ? voiceSummary(current, locale) : "";
  useEffect(() => stopSample, [model]);
  const close = () => {
    stopSample();
    setOpen(false);
  };
  return (
    <div className={`flex min-w-0 flex-col items-end gap-1 ${className}`}>
      <div
        role="group"
        aria-label={label}
        className="flex w-full min-w-0 items-center justify-end gap-2"
      >
        <span className="min-w-0 flex-1 text-left @md:flex-initial @md:text-right">
          <span className="text-ui block truncate font-medium">
            {title || t("common.voice.none")}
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
            label={t(of.sounding ? "common.voice.stop" : "common.voice.play", {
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
          {t("common.voice.change")}
        </Button>
      </div>
      {of && !open && <Said model={model} of={of} />}
      <VoiceSheet
        connection={connection}
        model={model}
        voices={voices}
        value={value}
        onChange={onChange}
        open={open}
        onClose={close}
      />
    </div>
  );
}
