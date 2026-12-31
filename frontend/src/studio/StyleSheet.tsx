import { useState } from "react";
import { Button, ChoiceCard, Sheet } from "@yuhuanowo/yunui";
import { ChevronDown } from "lucide-react";
import { t, tr } from "../i18n/index.ts";
import anime from "./style-examples/anime.webp";
import cinema from "./style-examples/cinema.webp";
import photo from "./style-examples/photo.webp";
import poster from "./style-examples/poster.webp";
import render from "./style-examples/render.webp";
import watercolor from "./style-examples/watercolor.webp";

const EXAMPLES = { photo, cinema, watercolor, anime, render, poster };

/**
 * A look is something to see before it is chosen: each card shows one picture drawn from the same description
 * and seed with only its style words, and says the words a press adds to the description.
 */
export default function StyleSheet({ add }: { add: (words: string) => void }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button
        variant="outline"
        className="w-full justify-between font-normal"
        onClick={() => setOpen(true)}
        data-testid="style-open"
      >
        <span className="text-muted-foreground">{t("studio.style.add")}</span>
        <ChevronDown size={14} />
      </Button>
      <Sheet
        open={open}
        onClose={() => setOpen(false)}
        title={t("studio.style.add")}
        closeLabel={t("studio.cancel")}
        className="sm:w-[min(30rem,calc(100vw-1.5rem))] sm:max-w-none"
      >
        <div className="grid grid-cols-1 gap-2 py-1 min-[360px]:grid-cols-2">
          {Object.entries(EXAMPLES).map(([key, picture]) => (
            <ChoiceCard
              key={key}
              data-testid={`style-${key}`}
              className="h-full"
              // i18n-keys: studio.style.
              title={tr(`studio.style.${key}.name`)}
              description={tr(`studio.style.${key}.words`)}
              media={
                <img
                  src={picture}
                  alt=""
                  width={256}
                  height={256}
                  loading="lazy"
                  className="aspect-square w-full object-cover"
                />
              }
              onClick={() => {
                add(tr(`studio.style.${key}.words`));
                setOpen(false);
              }}
            />
          ))}
        </div>
      </Sheet>
    </>
  );
}
