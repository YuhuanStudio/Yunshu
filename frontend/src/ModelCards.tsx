import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { FishAudioNotice } from "./FishAudioNotice";
import type { ReactNode } from "react";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { isKnownCapability } from "@yuhuanowo/yunui/model";
import { ModelCard } from "@yuhuanowo/yunui/model-card";
import { LocalModelIcon, modelLabel } from "./ui";
import { ModelModalities } from "./ModelModalities";
import { ModelSize } from "./ModelSize";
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
              capabilities={
                /vlm|omni/i.test(model.kind) && isKnownCapability("vision")
                  ? ["vision"]
                  : []
              }
              description={
                <span className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums">
                  <StatusIndicator status={state.status}>
                    {state.text}
                  </StatusIndicator>
                  <ModelModalities identity={identityOf(model.id)} />
                  <span>
                    <ModelSize gb={model.size_gb} />
                  </span>
                  <span>{retention(model)}</span>
                  {model.loaded && <ModelActivityCell model={model} />}
                </span>
              }
              onClick={() => open(model.id)}
            />
            <FishAudioNotice model={model} />
            <MemoryTakenNotice model={model} />
            <div className="absolute right-3 top-3 z-10">{tools(model.id)}</div>
          </div>
        );
      })}
    </div>
  );
}
