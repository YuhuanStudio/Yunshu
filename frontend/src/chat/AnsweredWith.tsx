import { LocalModelIcon, modelLabel } from "../ui";

/** The model behind an answer, quiet beside the name of who speaks. */
export function AnsweredWith({ model }: { model: string }) {
  return (
    <span
      data-testid="answered-with"
      title={model}
      className="inline-flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground"
    >
      <LocalModelIcon id={model} size={14} />
      <span className="truncate">{modelLabel(model)}</span>
    </span>
  );
}
