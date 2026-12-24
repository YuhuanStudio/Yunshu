import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { FishAudioNotice } from "./FishAudioNotice";
import type { ReactNode } from "react";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { ModelCard } from "@yuhuanowo/yunui/model-card";
import { LocalModelIcon, modelLabel, sizeGb } from "./ui";
import { ModelModalities } from "./ModelModalities";
import { ModelActivityCell } from "./ModelsActivity";
import { identityOf } from "./model-directory";
import { modelState, retention } from "./model-state";
import type { Model } from "./ui";

/** The library as cards: one per model, with the same pin and compare controls as the table. */
export default function ModelCards({
  items,
  open,
  tools,
}: {
  items: Model[];
  open: (id: string | null) => void;
  tools: (id: string) => ReactNode;
}) {
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
      {items.map((model) => {
        const state = modelState(model);
        return (
          <div key={model.id} className="relative">
            <ModelCard
              name={modelLabel(model.id)}
              icon={<LocalModelIcon id={model.id} />}
              ids={modelLabel(model.id) === model.id ? [] : [model.id]}
              // the footer holds what does not change, the line above it the state
              developer={{ label: identityOf(model.id).developer ?? "" }}
              context={sizeGb(model.size_gb)}
              description={
                <>
                  <span className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums">
                    <StatusIndicator status={state.status}>
                      {state.text}
                    </StatusIndicator>
                    <ModelModalities identity={identityOf(model.id)} />
                    {model.loaded && <span>{retention(model)}</span>}
                    {model.loaded && <ModelActivityCell model={model} />}
                  </span>
                  <MemoryTakenNotice model={model} />
                </>
              }
              onClick={() => open(model.id)}
            />
            <FishAudioNotice model={model} />
            <div className="absolute right-3 top-3 z-10">{tools(model.id)}</div>
          </div>
        );
      })}
    </div>
  );
}
