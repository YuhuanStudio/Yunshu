import { useState } from "react";
import { ChevronDown } from "lucide-react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Input,
} from "@yuhuanowo/yunui";
import { t } from "./i18n";
import {
  SAMPLING_FIELDS,
  parseSampling,
  type Sampling,
} from "./playground-sampling";

/** The rarer sampling parameters, folded away until asked for (open when one is set). */
export default function PlaygroundSampling({
  value,
  onChange,
}: {
  value: Sampling;
  onChange: (next: Sampling) => void;
}) {
  const set = Object.keys(value).length;
  // open when something is set (a model's default may arrive after the first render), until the user says
  const [chosen, setOpen] = useState<boolean | null>(null);
  const open = chosen ?? set > 0;
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          className="-mx-2 h-8 w-[calc(100%+1rem)] justify-between px-2 text-xs font-normal"
        >
          {set > 0
            ? t("playground.params.moreSet", { count: set })
            : t("playground.params.more")}
          <ChevronDown
            size={14}
            className={`text-muted-foreground transition-transform duration-(--dur-fast) ${open ? "rotate-180" : ""}`}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent className="-mx-1">
        <div className="space-y-2 px-1 pb-1 pt-2">
          {SAMPLING_FIELDS.map((f) => (
            <div
              key={f.key}
              className="flex items-center justify-between gap-3 text-xs"
            >
              <label htmlFor={`sampling-${f.key}`}>
                {t(`playground.params.${f.key}`)}
              </label>
              <Input
                id={`sampling-${f.key}`}
                type="number"
                min={0}
                max={f.key === "seed" ? undefined : f.max}
                step={f.step}
                className="h-8 w-36 text-right text-xs"
                placeholder={t("playground.params.thinkAuto")}
                value={value[f.key] ?? ""}
                onChange={(e) =>
                  onChange(
                    parseSampling({
                      ...value,
                      [f.key]:
                        e.target.value === ""
                          ? undefined
                          : Number(e.target.value),
                    }),
                  )
                }
              />
            </div>
          ))}
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
