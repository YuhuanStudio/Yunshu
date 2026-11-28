import {
  ArrowRight,
  AudioLines,
  Boxes,
  Image as ImageIcon,
  ListOrdered,
  Shapes,
  Type,
  Video,
  type LucideIcon,
} from "lucide-react";
import { has, t, tr } from "./i18n/index.ts";
import { modalitiesOf, type ModelIdentity } from "./model-directory";

const ICON: Record<string, LucideIcon> = {
  text: Type,
  image: ImageIcon,
  audio: AudioLines,
  video: Video,
  embedding: Boxes,
  score: ListOrdered,
};

const label = (m: string) =>
  has(`models.modality.${m}`) ? tr(`models.modality.${m}`) : m;

/** Modality glyphs of a model: what it takes in, an arrow, what it gives out. The lists are the engine's own. */
export function ModelModalities({
  identity,
  className = "",
}: {
  identity: Pick<ModelIdentity, "inputs" | "outputs" | "kind">;
  className?: string;
}) {
  const { inputs, outputs } = modalitiesOf(identity);
  if (!inputs.length && !outputs.length) return null;
  const names = (list: string[]) => list.map(label).join(", ");
  const glyphs = (list: string[]) =>
    list.map((m) => {
      const Icon = ICON[m] ?? Shapes;
      return <Icon key={m} size={13} strokeWidth={1.75} aria-hidden="true" />;
    });
  const summary = t("models.modality.summary", {
    inputs: names(inputs),
    outputs: names(outputs),
  });
  return (
    <span
      role="img"
      aria-label={summary}
      title={summary}
      className={`inline-flex items-center gap-1 text-muted-foreground ${className}`}
    >
      <span className="inline-flex items-center gap-0.5">{glyphs(inputs)}</span>
      <ArrowRight size={11} aria-hidden="true" />
      <span className="inline-flex items-center gap-0.5">{glyphs(outputs)}</span>
    </span>
  );
}

/** The modalities as words ("Text, Image, Audio → Text"), for places that need text. */
export function modalitySummary(
  identity: Pick<ModelIdentity, "inputs" | "outputs" | "kind">,
): string {
  const { inputs, outputs } = modalitiesOf(identity);
  if (!inputs.length && !outputs.length) return "";
  return t("models.modality.summary", {
    inputs: inputs.map(label).join(", "),
    outputs: outputs.map(label).join(", "),
  });
}
