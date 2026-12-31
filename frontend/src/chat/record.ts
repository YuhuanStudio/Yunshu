/** The microphone for a spoken prompt: one press starts, the next stops and hands over the recording. */
let recorder: MediaRecorder | null = null;

export async function toggleRecording(
  setRecording: (on: boolean) => void,
  done: (clip: File) => void,
  /** The name the recording is kept under. */
  name: string,
) {
  if (recorder?.state === "recording") return recorder.stop();
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const chunks: Blob[] = [];
  const made = new MediaRecorder(stream);
  recorder = made;
  made.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  made.onstop = () => {
    stream.getTracks().forEach((track) => track.stop());
    setRecording(false);
    const type = made.mimeType || "audio/webm";
    const at = new Date().toTimeString().slice(0, 8).replace(/:/g, ".");
    done(new File(chunks, `${name} ${at}.webm`, { type }));
  };
  made.start();
  setRecording(true);
}
