import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { FishAudioNotice } from "./FishAudioNotice";
import type { ReactNode } from "react";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { ModelCard } from "@yuhuanowo/yunui/model-card";
import { modelLabel, type Model } from "./ui";
import { ModelSize } from "./ModelSize";
import LocalModelIcon, { useModelIconUrl } from "./LocalModelIcon";
import { useCapabilities } from "./model-capabilities";
import { ModelModalities } from "./ModelModalities";
import { ModelActivityCell } from "./ModelsActivity";
import { identityOf } from "./model-directory";
import { modelState, retention } from "./model-state";
import { DiskProblem } from "./ModelTable";
import { LoadFailure } from "./LoadFailure";

/** 131072 -> "128K", as ModelCard's own context word reads. */
const contextText = (n: number) =>
  n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);

function LibraryCard({
  model,
  open,
  tools,
}: {
  model: Model;
  open: (id: string | null) => void;
  tools: (id: string) => ReactNode;
}) {
  const state = modelState(model);
  const identity = identityOf(model.id);
  const capabilities = useCapabilities(model.id);
  const developerIcon = useModelIconUrl(model.id);
  return (
    <div className="relative">
      <ModelCard
        name={modelLabel(model.id)}
        icon={<LocalModelIcon id={model.id} />}
        ids={modelLabel(model.id) === model.id ? [] : [model.id]}
        capabilities={capabilities}
        // the footer holds what does not change, the line above it the state
        developer={{
          label: identity.developer ?? "",
          iconUrl: identity.developer
            ? (developerIcon ?? undefined)
            : undefined,
        }}
        context={
          identity.contextLength
            ? contextText(identity.contextLength)
            : undefined
        }
        price={<ModelSize gb={model.size_gb} />}
        description={
          <>
            <span className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums">
              <StatusIndicator status={state.status}>
                {state.text}
              </StatusIndicator>
              <ModelModalities identity={identity} />
              {model.loaded && <span>{retention(model)}</span>}
              {model.loaded && <ModelActivityCell model={model} />}
            </span>
            {model.disk?.problem && <DiskProblem text={model.disk.problem} />}
            <MemoryTakenNotice model={model} />
          </>
        }
        onClick={() => open(model.id)}
      />
      <FishAudioNotice model={model} />
      {/* outside the card's button: it has a disclosure of its own */}
      {model.error && <LoadFailure raw={model.error} />}
      {/* the card's top right is its capability marks: pin and compare stand beside the icon */}
      <div className="absolute left-16 top-4 z-10">{tools(model.id)}</div>
    </div>
  );
}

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
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 @min-[60rem]/page:grid-cols-3">
      {items.map((model) => (
        <LibraryCard key={model.id} model={model} open={open} tools={tools} />
      ))}
    </div>
  );
}
