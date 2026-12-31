/**
 * The one list a voice is chosen from: name, a line of what it is, and a button that plays it. Built of YunUI's popover,
 * menu search, menu, list row and icon button: its `Picker` has no place for a second control on a row.
 */
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSearch,
  DropdownMenuTrigger,
  IconButton,
  ListItem,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Spinner,
} from "@yuhuanowo/yunui";
import {
  AudioLines,
  Check,
  ChevronDown,
  ListFilter,
  Play,
  Square,
} from "lucide-react";
import {
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
  type KeyboardEvent,
} from "react";
import type { Connection } from "../api";
import { t, useLocale } from "../i18n/index.ts";
import { currentCall, subscribe } from "../live/call.ts";
import { getJson } from "../studio/studio-net";
import { modelLabel } from "../ui";
import {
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
  parseVoices,
  sampleLanguage,
  type Voice,
} from "./voices.ts";
import { voiceEssence, voiceLine, voiceNote, voiceTitle } from "./words.ts";

/** The voices of a speech model (of the loaded one when none is named); null while asking. */
export function useVoices(
  connection: Connection,
  model: string,
  again: unknown = 0,
): Voice[] | null {
  const [got, setGot] = useState<{ for: string; voices: Voice[] } | null>(null);
  useEffect(() => {
    let live = true;
    getJson<unknown>(
      connection,
      "/audio/voices",
      undefined,
      model ? { model } : {},
    ).then(
      (p) => live && setGot({ for: model, voices: parseVoices(p) }),
      () => live && setGot({ for: model, voices: [] }),
    );
    return () => {
      live = false;
    };
  }, [connection, model, again]);
  // the list of the model shown before says nothing of this one
  return got?.for === model ? got.voices : null;
}

export function VoicePicker({
  connection,
  model,
  voices,
  value,
  onChange,
  label,
  className = "w-full",
  chip,
  align = "start",
}: {
  connection: Connection;
  /** The model that speaks; "" leaves the samples off. */
  model: string;
  voices: readonly Voice[];
  value: string;
  onChange: (id: string) => void;
  /** Accessible name of the control. */
  label: string;
  className?: string;
  /** Beside a composer's tool chip, as part of it: the voice icon with the name, or the icon alone. */
  chip?: "name" | "icon";
  /** Which edge of the control the list lines up with. */
  align?: "start" | "end";
}) {
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("");
  const list = useRef<HTMLDivElement>(null);
  const names = useId();
  const sample = useSyncExternalStore(subscribeSample, currentSample);
  const talking = !!useSyncExternalStore(subscribe, currentCall);

  const all = offered(voices);
  const current = chosen(voices, value);
  // a name the list does not have is one the engine maps (an OpenAI name): it is shown as it is
  const title = current
    ? voiceTitle(current)
    : value.slice(0, 1).toUpperCase() + value.slice(1);
  const essence = current ? voiceEssence(current, locale) : "";
  const name = [`${label}: ${title}`, essence].filter(Boolean).join(" · ");
  const long = all.length > LONG;
  const groups = grouped(all, locale);
  const headed = long && groups.length > 1;
  const heading = (key: string) =>
    key === "custom"
      ? t("common.voice.yours")
      : key === "multi"
        ? t("common.voice.multi")
        : key === "other"
          ? t("common.voice.other")
          : languageName(key, locale);
  const shown = groups
    .filter((g) => !language || g.key === language)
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

  const close = (next: boolean) => {
    setOpen(next);
    if (!next) {
      // a sample belongs to the list: it stops when the list goes
      stopSample();
      setQuery("");
      setLanguage("");
    }
  };
  useEffect(() => stopSample, [model]);
  // the chosen voice is in view when the list opens, wherever its language stands
  useEffect(() => {
    if (!open) return;
    const frame = requestAnimationFrame(() =>
      list.current
        ?.querySelector("[aria-current]")
        ?.scrollIntoView({ block: "center" }),
    );
    return () => cancelAnimationFrame(frame);
  }, [open]);

  // arrows go from voice to voice, left and right between a voice and its play button
  const step = (e: KeyboardEvent) => {
    const rows = [
      ...(list.current?.querySelectorAll<HTMLElement>("[data-voice]") ?? []),
    ];
    const item = (e.target as HTMLElement).closest("li");
    const at = rows.findIndex((r) => item?.contains(r));
    const go = (to: HTMLElement | null | undefined) => {
      if (!to) return;
      e.preventDefault();
      to.focus();
    };
    if (e.key === "ArrowDown") go(rows[at + 1] ?? rows[0]);
    else if (e.key === "ArrowUp") go(rows[at - 1] ?? rows[rows.length - 1]);
    else if (at < 0) return;
    else if (e.key === "ArrowRight")
      go(item?.querySelector<HTMLElement>("[data-play]"));
    else if (e.key === "ArrowLeft") go(rows[at]);
  };

  const row = (v: Voice) => {
    const request: SampleRequest = {
      model,
      voice: v.id,
      language: sampleLanguage(v, locale),
    };
    const state: Sample | null =
      sample.key === sampleKey(request) ? sample : null;
    const sounding = state?.status === "playing" || state?.status === "loading";
    const name = voiceTitle(v);
    const line = voiceLine(v, locale);
    const picked = current?.id === v.id;
    const what = `${names}-${v.id}`;
    return (
      <li key={v.id}>
        <div className="flex items-center gap-1">
          <ListItem
            selected={picked}
            data-voice={v.id}
            className="min-w-0 flex-1 gap-2 py-1.5"
            onClick={() => {
              onChange(v.id);
              close(false);
            }}
          >
            <span className="min-w-0 flex-1">
              <span id={what} className="text-ui block truncate">
                {name}
              </span>
              {line && (
                <span
                  className="text-muted-foreground text-2xs block truncate"
                  title={voiceNote(v, locale)}
                >
                  {line}
                </span>
              )}
            </span>
            {picked && <Check size={14} aria-hidden className="shrink-0" />}
          </ListItem>
          {model && v.preview && (
            <IconButton
              size="sm"
              // a round button one can see, filled while it sounds
              className={`shrink-0 rounded-full ${sounding ? "bg-foreground! text-background!" : "bg-muted"}`}
              data-play={v.id}
              pressed={sounding}
              aria-describedby={what}
              label={t(sounding ? "common.voice.stop" : "common.voice.play", {
                name,
              })}
              disabled={talking}
              icon={
                state?.status === "loading" ? (
                  <Spinner size="sm" />
                ) : sounding ? (
                  <Square />
                ) : (
                  <Play />
                )
              }
              onClick={() => void playSample(connection, request)}
            />
          )}
        </div>
        <div role="status" className="text-2xs px-2">
          {state?.status === "loading" && (
            <span className="sr-only">{t("common.voice.making")}</span>
          )}
          {state?.status === "failed" && (
            <p className="text-error m-0 pb-1" data-testid="voice-failed">
              {state.code === "live_talk_running"
                ? t("common.voice.live")
                : t("common.voice.failed", { reason: state.reason })}
            </p>
          )}
          {state?.status === "ask" && (
            <div
              className="flex flex-col items-start gap-1 pb-1"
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
              <Button
                size="sm"
                variant="outline"
                onClick={() => void playSample(connection, request, true)}
              >
                {t("common.voice.load")}
              </Button>
            </div>
          )}
        </div>
      </li>
    );
  };

  return (
    <Popover open={open} onOpenChange={close}>
      {/* the box a settings row and a form size, as they size the other fields */}
      <div className={className}>
        <PopoverTrigger asChild>
          {chip ? (
            <Button
              variant="ghost"
              size="sm"
              className={`bg-selected text-foreground h-8 min-w-0 gap-1.5 rounded-full ${chip === "icon" ? "w-8 px-0" : "px-2.5"}`}
              aria-label={name}
              title={name}
              data-testid="voice-picker"
            >
              <AudioLines size={14} aria-hidden className="shrink-0" />
              {chip === "name" && (
                <span className="min-w-0 truncate">{title}</span>
              )}
            </Button>
          ) : (
            <Button
              variant="outline"
              // a field beside the console's other fields, not a button
              className="bg-card w-full justify-between gap-2 text-sm font-medium"
              aria-label={name}
              data-testid="voice-picker"
            >
              <span className="min-w-0 flex-1 truncate text-left">
                {title || t("common.voice.none")}
                {essence && (
                  <span className="text-muted-foreground font-normal">
                    {" · "}
                    {essence}
                  </span>
                )}
              </span>
              <ChevronDown size={14} aria-hidden className="shrink-0" />
            </Button>
          )}
        </PopoverTrigger>
      </div>
      <PopoverContent
        align={align}
        className="flex w-[min(22rem,calc(100vw-1rem))] flex-col gap-2 p-2"
        data-testid="voice-list"
        onKeyDown={step}
        aria-label={label}
      >
        {long && (
          <div className="flex items-center gap-1">
            <DropdownMenuSearch
              className="m-0 min-w-0 flex-1"
              value={query}
              onValueChange={setQuery}
              labels={{
                search: t("common.voice.search"),
                clear: t("common.voice.clearSearch"),
              }}
            />
            {groups.length > 1 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <IconButton
                    size="sm"
                    pressed={!!language}
                    label={
                      language
                        ? `${t("common.voice.language")}: ${heading(language)}`
                        : t("common.voice.language")
                    }
                    icon={<ListFilter />}
                  />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  <DropdownMenuRadioGroup
                    value={language || "all"}
                    onValueChange={(v) => setLanguage(v === "all" ? "" : v)}
                  >
                    <DropdownMenuRadioItem value="all">
                      {t("common.voice.allLanguages")}
                    </DropdownMenuRadioItem>
                    {groups.map((g) => (
                      <DropdownMenuRadioItem key={g.key} value={g.key}>
                        {heading(g.key)}
                      </DropdownMenuRadioItem>
                    ))}
                  </DropdownMenuRadioGroup>
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </div>
        )}
        <div ref={list} className="max-h-[min(20rem,45dvh)] overflow-y-auto">
          {shown.map((g) => (
            <section key={g.key} aria-label={heading(g.key)}>
              {headed && (
                <h3 className="text-muted-foreground text-2xs m-0 px-2 pb-1 pt-2 font-semibold">
                  {heading(g.key)}
                </h3>
              )}
              <ul className="m-0 list-none p-0">{g.voices.map(row)}</ul>
            </section>
          ))}
          {!shown.length && (
            <p className="text-muted-foreground text-ui m-0 px-2 py-4 text-center">
              {t(
                all.length ? "common.voice.noMatch" : "common.voice.noneNamed",
              )}
            </p>
          )}
        </div>
        {talking && (
          <p className="text-muted-foreground text-2xs m-0 px-2">
            {t("common.voice.live")}
          </p>
        )}
      </PopoverContent>
    </Popover>
  );
}
