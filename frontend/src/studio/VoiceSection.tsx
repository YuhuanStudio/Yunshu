import { useCallback, useEffect, useRef, useState } from "react";
import { Alert, Button, Field, InlineStatus } from "@yuhuanowo/yunui";
import { ChatMessage } from "@yuhuanowo/yunui/chat";
import { MediaEmptyState, Waveform } from "@yuhuanowo/yunui/patterns";
import { Mic, PhoneOff, Plug } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import {
  IDLE_PROBE,
  probeRealtime,
  realtimeTarget,
  type RealtimeProbe,
} from "../realtime-probe";
import type { Engine } from "../ui";
import { StreamPlayer } from "./studio-audio";
import { floatToPcm16B64, pcm16ToFloat, voiceEvent } from "./studio-lib";
import {
  KINDS,
  StudioLayout,
  MediaHistory,
  StudioModelField,
  ensureLoaded,
  useChosenModel,
  useStudioHistory,
  useStudioModels,
} from "./studio-parts";
import { microphoneAvailable } from "../secure-context.ts";

interface Turn {
  role: "user" | "assistant";
  text: string;
}

/** Talk to a model over `/v1/realtime`: hold the button to speak, release to send; captions follow live. */
export function VoiceSection({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const models = useStudioModels(engine, KINDS.voice);
  const [model, setModel] = useChosenModel(models);
  // A speech model talks by itself. A text or vision model needs speech recognition and a voice beside it.
  const all = engine.status?.models ?? [];
  const chosen = models.find((m) => m.id === model);
  const cascade =
    !!chosen &&
    chosen.kind !== "omni" &&
    !all.some((m) => m.kind === "omni" && m.loaded);
  const helpers = cascade
    ? (["asr", "tts"] as const).map((kind) => ({
        kind,
        model: all
          .filter((m) => m.kind === kind)
          .sort((a, b) => Number(b.loaded) - Number(a.loaded))[0],
      }))
    : [];
  const missing = helpers.filter((h) => !h.model).map((h) => h.kind);
  const [probe, setProbe] = useState<RealtimeProbe>(IDLE_PROBE);
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [talking, setTalking] = useState(false);
  const [micStream, setMicStream] = useState<MediaStream | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState<string | null>(null);
  const ws = useRef<WebSocket | null>(null);
  const player = useRef<StreamPlayer | null>(null);
  const mic = useRef<{ stop: () => void } | null>(null);
  // True from the press until release, hang-up or leaving: the permission prompt may answer later.
  const wanted = useRef(false);
  const turnsRef = useRef(turns);
  turnsRef.current = turns;
  const history = useStudioHistory("voice");

  useEffect(() => {
    let live = true;
    void probeRealtime(connection, (p) => live && setProbe(p));
    return () => {
      live = false;
    };
  }, [connection]);

  const save = useCallback(() => {
    const ts = turnsRef.current;
    if (!ts.length) return;
    void history.add({
      title:
        ts.find((x) => x.role === "user")?.text.slice(0, 80) ||
        ts[0].text.slice(0, 80),
      model,
      meta: { turns: ts },
      blob: null,
    });
  }, [history, model]);

  const hangUp = useCallback(() => {
    wanted.current = false;
    mic.current?.stop();
    mic.current = null;
    player.current?.stop();
    player.current = null;
    ws.current?.close();
    ws.current = null;
    setConnected(false);
    setTalking(false);
  }, []);
  useEffect(() => () => hangUp(), [hangUp]);

  async function connect() {
    setError(null);
    setConnecting(true);
    try {
      await ensureLoaded(connection, models, model);
      // the server only uses recognition and voices that are loaded
      for (const h of helpers)
        if (h.model) await ensureLoaded(connection, all, h.model.id);
      const target = realtimeTarget(connection);
      const sock = new WebSocket(
        `${target.url}?model=${encodeURIComponent(model)}`,
        target.protocols,
      );
      ws.current = sock;
      player.current = new StreamPlayer(24000);
      sock.onopen = () => {
        // push to talk: no server voice detection, the button decides when a turn ends
        sock.send(
          JSON.stringify({
            type: "session.update",
            session: {
              type: "realtime",
              audio: { input: { turn_detection: null, transcription: {} } },
            },
          }),
        );
        setConnected(true);
        setConnecting(false);
      };
      sock.onmessage = (m) => {
        let ev;
        try {
          ev = voiceEvent(JSON.parse(String(m.data)));
        } catch {
          return;
        }
        if (ev.kind === "user")
          setTurns((ts) => [...ts, { role: "user", text: ev.text }]);
        else if (ev.kind === "assistantDelta")
          setTurns((ts) => {
            const last = ts[ts.length - 1];
            return last?.role === "assistant"
              ? [
                  ...ts.slice(0, -1),
                  { role: "assistant", text: last.text + ev.text },
                ]
              : [...ts, { role: "assistant", text: ev.text }];
          });
        else if (ev.kind === "audio")
          player.current?.push(pcm16ToFloat(ev.b64));
        else if (ev.kind === "error")
          setError(ev.message || t("studio.voice.failed"));
      };
      sock.onerror = () => {
        setError(t("studio.voice.failed"));
        setConnecting(false);
      };
      sock.onclose = () => {
        setConnected(false);
        setConnecting(false);
      };
    } catch {
      setError(t("studio.voice.failed"));
      setConnecting(false);
    }
  }

  async function press() {
    if (!ws.current || ws.current.readyState !== WebSocket.OPEN || talking)
      return;
    // speaking over the model stops it
    player.current?.stop();
    player.current = new StreamPlayer(24000);
    ws.current.send(JSON.stringify({ type: "response.cancel" }));
    if (!microphoneAvailable()) {
      setError(t("studio.rec.insecure"));
      return;
    }
    wanted.current = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // nobody is holding the button any more (a short tap, hang-up, another page): the microphone goes off
      if (!wanted.current || mic.current) {
        stream.getTracks().forEach((tr) => tr.stop());
        return;
      }
      const ctx = new AudioContext({ sampleRate: 24000 });
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (e) => {
        if (ws.current?.readyState === WebSocket.OPEN)
          ws.current.send(
            JSON.stringify({
              type: "input_audio_buffer.append",
              audio: floatToPcm16B64(e.inputBuffer.getChannelData(0)),
            }),
          );
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      mic.current = {
        stop: () => {
          proc.disconnect();
          src.disconnect();
          stream.getTracks().forEach((tr) => tr.stop());
          void ctx.close();
          setMicStream(null);
        },
      };
      setMicStream(stream);
      setTalking(true);
    } catch {
      setError(t("studio.rec.denied"));
    }
  }
  function release() {
    wanted.current = false;
    if (!talking) return;
    mic.current?.stop();
    mic.current = null;
    setTalking(false);
    ws.current?.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
    ws.current?.send(JSON.stringify({ type: "response.create" }));
  }

  const unavailable = probe.state === "error" || probe.state === "closed";
  const controls = (
    <>
      <StudioModelField
        models={models}
        value={model}
        onChange={setModel}
        label={t("studio.model")}
      />
      {missing.map((kind) => (
        <div key={kind} data-testid={`voice-missing-${kind}`}>
          <Alert variant="warning">
            {t(
              kind === "asr" ? "studio.voice.needAsr" : "studio.voice.needTts",
            )}{" "}
            <a className="underline" href="#/downloads">
              {t("studio.voice.download")}
            </a>
          </Alert>
        </div>
      ))}
      <Field label={t("studio.voice.status")}>
        <div data-testid="voice-probe">
          <InlineStatus
            status={
              probe.state === "connecting" || probe.state === "idle"
                ? "processing"
                : unavailable && probe.firstEventMs == null
                  ? "failed"
                  : "completed"
            }
            label={
              probe.state === "connecting" || probe.state === "idle"
                ? t("studio.voice.checking")
                : unavailable && probe.firstEventMs == null
                  ? t("studio.voice.unavailable", { reason: probe.error ?? "" })
                  : t("studio.voice.available", {
                      ms: Math.round(probe.firstEventMs ?? 0),
                    })
            }
          />
        </div>
      </Field>
      {connected ? (
        <Button
          className="w-full"
          variant="outline"
          onClick={() => {
            save();
            hangUp();
          }}
          data-testid="voice-hangup"
        >
          <PhoneOff className="size-4" />
          {t("studio.voice.hangUp")}
        </Button>
      ) : (
        <Button
          className="w-full"
          disabled={
            !model ||
            connecting ||
            missing.length > 0 ||
            (unavailable && probe.firstEventMs == null)
          }
          onClick={() => void connect()}
          data-testid="voice-connect"
        >
          <Plug className="size-4" />
          {connecting ? t("studio.working") : t("studio.voice.connect")}
        </Button>
      )}
    </>
  );

  return (
    <StudioLayout controls={controls}>
      <div
        className="flex min-h-[28rem] flex-col gap-3"
        data-testid="voice-result"
      >
        {error && <Alert variant="error">{error}</Alert>}
        <div
          className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto"
          aria-live="polite"
          data-testid="voice-captions"
        >
          {turns.length === 0 && (
            <div className="m-auto">
              <MediaEmptyState
                icon={Mic}
                title={t("studio.voice.emptyTitle")}
                description={t(
                  connected ? "studio.voice.hold" : "studio.voice.empty",
                )}
              />
            </div>
          )}
          {turns.map((x, i) => (
            <ChatMessage
              key={i}
              role={x.role}
              name={x.role === "user" ? t("studio.voice.you") : model}
            >
              {x.text}
            </ChatMessage>
          ))}
        </div>
        {micStream && (
          <Waveform live={micStream} label={t("studio.voice.level")} />
        )}
        <Button
          size="lg"
          variant={talking ? undefined : "outline"}
          disabled={!connected}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            void press();
          }}
          onPointerUp={release}
          onPointerCancel={release}
          onKeyDown={(e) => {
            if (e.key === " " && !e.repeat) {
              e.preventDefault();
              void press();
            }
          }}
          onKeyUp={(e) => e.key === " " && release()}
          data-testid="voice-talk"
        >
          <Mic className="size-5" />
          {talking ? t("studio.voice.release") : t("studio.voice.talk")}
        </Button>
      </div>
      <MediaHistory
        entries={history.entries}
        onOpen={(e) => setTurns((e.meta as { turns?: Turn[] }).turns ?? [])}
        onRemove={(id) => void history.remove(id)}
        onClear={() => void history.clear()}
        onDownload={(e) =>
          saveBlob(
            `yunshu-${e.id}.txt`,
            new Blob(
              [
                ((e.meta as { turns?: Turn[] }).turns ?? [])
                  .map(
                    (x) =>
                      `${x.role === "user" ? t("studio.voice.you") : e.model}: ${x.text}`,
                  )
                  .join("\n"),
              ],
              { type: "text/plain;charset=utf-8" },
            ),
          )
        }
      />
    </StudioLayout>
  );
}
