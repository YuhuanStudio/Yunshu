import { useState } from "react";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
  Field,
  NumberInput,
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
    <Accordion
      type="single"
      collapsible
      value={open ? "more" : ""}
      onValueChange={(v) => setOpen(v === "more")}
    >
      <AccordionItem value="more">
        <AccordionTrigger>
          {set > 0
            ? t("playground.params.moreSet", { count: set })
            : t("playground.params.more")}
        </AccordionTrigger>
        <AccordionContent>
          <div className="space-y-2">
            {SAMPLING_FIELDS.map((f) => (
              <Field
                key={f.key}
                layout="row"
                label={t(`playground.params.${f.key}`)}
              >
                <NumberInput
                  id={`sampling-${f.key}`}
                  allowEmpty
                  min={0}
                  max={f.key === "seed" ? undefined : f.max}
                  step={f.step}
                  className="w-36"
                  placeholder={t("playground.params.thinkAuto")}
                  value={value[f.key] ?? undefined}
                  onChange={(v) =>
                    onChange(parseSampling({ ...value, [f.key]: v }))
                  }
                />
              </Field>
            ))}
          </div>
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  );
}
