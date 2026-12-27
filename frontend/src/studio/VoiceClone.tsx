import { dropLabels } from "../drop-labels.ts";
import { useState } from "react";
import {
  Alert,
  Button,
  Checkbox,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  FileDropzone,
  Input,
  Textarea,
  Field,
} from "@yuhuanowo/yunui";
import { Mic, Square } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { errText } from "./studio-parts";
import { useRecorder } from "./studio-audio";
import { postJson } from "./studio-net";

/** One recording the user either speaks now or uploads. */
function Take({
  label,
  hint,
  blob,
  onBlob,
}: {
  label: string;
  hint: string;
  blob: Blob | null;
  onBlob: (b: Blob | null) => void;
}) {
  const rec = useRecorder();
  return (
    <Field label={label} hint={hint}>
      <div className="flex flex-wrap items-center gap-2">
        {rec.recording ? (
          <Button size="sm" variant="outline" onClick={() => void rec.stop().then(onBlob)}>
            <Square className="size-4" />
            {t("studio.rec.stop", { s: rec.seconds })}
          </Button>
        ) : (
          <Button size="sm" variant="outline" onClick={() => void rec.start()}>
            <Mic className="size-4" />
            {t("studio.rec.start")}
          </Button>
        )}
        <span className="text-xs text-muted-foreground">
          {blob ? t("studio.rec.have", { kb: Math.round(blob.size / 1024) }) : t("studio.rec.none")}
        </span>
      </div>
      {rec.error && <p className="text-xs text-error">{t("studio.rec.denied")}</p>}
      <FileDropzone labels={dropLabels()} accept="audio/*" onFiles={(f) => f[0] && onBlob(f[0])} label={t("studio.rec.upload")} className="mt-2" />
    </Field>
  );
}

/** Clone a voice from a short recording: the consent recording first (a person saying they agree), then the sample. */
export function VoiceCloneDialog({
  open,
  onClose,
  connection,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  connection: Connection;
  onCreated: (id: string) => void;
}) {
  const [name, setName] = useState("");
  const [language, setLanguage] = useState("");
  const [consent, setConsent] = useState<Blob | null>(null);
  const [sample, setSample] = useState<Blob | null>(null);
  const [refText, setRefText] = useState("");
  const [agree, setAgree] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ready = name.trim() && language.trim() && consent && sample && agree;

  async function create() {
    if (!ready || busy) return;
    setBusy(true);
    setError(null);
    try {
      const cform = new FormData();
      cform.append("name", name.trim());
      cform.append("language", language.trim());
      cform.append("recording", consent, "consent.webm");
      const c = await postJson<{ id: string }>(connection, "/audio/voice_consents", { form: cform });
      const vform = new FormData();
      vform.append("type", "audio_sample");
      vform.append("name", name.trim());
      vform.append("consent", c.id);
      vform.append("audio_sample", sample, "sample.webm");
      if (refText.trim()) vform.append("ref_text", refText.trim());
      const v = await postJson<{ id: string }>(connection, "/audio/voices", { form: vform });
      onCreated(v.id);
      onClose();
    } catch (e) {
      setError(errText(e) || t("studio.clone.failed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-y-auto" data-testid="clone-dialog">
        <DialogTitle>{t("studio.clone.title")}</DialogTitle>
        <DialogDescription>{t("studio.clone.desc")}</DialogDescription>
        <div className="space-y-4">
          <Field label={t("studio.clone.name")}>
            <Input value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label={t("studio.clone.language")} hint={t("studio.clone.languageHint")}>
            <Input value={language} onChange={(e) => setLanguage(e.target.value)} placeholder="zh-TW" />
          </Field>
          <Take label={t("studio.clone.consent")} hint={t("studio.clone.consentHint")} blob={consent} onBlob={setConsent} />
          <Take label={t("studio.clone.sample")} hint={t("studio.clone.sampleHint")} blob={sample} onBlob={setSample} />
          <Field label={t("studio.clone.refText")} hint={t("studio.clone.refTextHint")}>
            <Textarea autoGrow maxRows={16} rows={2} value={refText} onChange={(e) => setRefText(e.target.value)} />
          </Field>
          <Field layout="check" label={t("studio.clone.agree")}>
            <Checkbox
              checked={agree}
              onCheckedChange={(on) => setAgree(on === true)}
            />
          </Field>
          {error && <Alert variant="error">{error}</Alert>}
          <div className="flex justify-end gap-2">
            <Button variant="outline" onClick={onClose}>
              {t("studio.cancel")}
            </Button>
            <Button disabled={!ready || busy} onClick={() => void create()}>
              {busy ? t("studio.working") : t("studio.clone.create")}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
