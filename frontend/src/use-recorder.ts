import { useCallback, useEffect, useRef, useState } from "react";
import { microphoneAvailable } from "./secure-context.ts";

/** Microphone recording in the browser: `start()` asks for the mic, `stop()` resolves with the clip. */
export function useRecorder() {
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const timer = useRef<number | undefined>(undefined);
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const finish = useRef<((b: Blob) => void) | null>(null);
  const alive = useRef(true);

  const start = useCallback(async () => {
    setError(null);
    if (!microphoneAvailable()) {
      setError("insecure");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!alive.current) {
        // closed while the browser was still asking
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const mr = new MediaRecorder(stream);
      chunks.current = [];
      mr.ondataavailable = (e) => e.data.size && chunks.current.push(e.data);
      mr.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        window.clearInterval(timer.current);
        setRecording(false);
        finish.current?.(
          new Blob(chunks.current, { type: mr.mimeType || "audio/webm" }),
        );
        finish.current = null;
      };
      rec.current = mr;
      mr.start();
      setSeconds(0);
      setRecording(true);
      timer.current = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    } catch (e) {
      setError(e instanceof Error ? e.name : "error");
    }
  }, []);
  const stop = useCallback(
    () =>
      new Promise<Blob | null>((resolve) => {
        if (!rec.current || rec.current.state === "inactive")
          return resolve(null);
        finish.current = resolve;
        rec.current.stop();
      }),
    [],
  );
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      window.clearInterval(timer.current);
      if (rec.current?.state === "recording") rec.current.stop();
    };
  }, []);
  return { recording, seconds, error, start, stop };
}
