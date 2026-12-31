import { toast } from "@yuhuanowo/yunui";
import { useSyncExternalStore } from "react";
import { imageBlob } from "./chat/keep-image.ts";
import { ApiError, type Connection } from "./api.ts";
import { sayGone } from "./default-gone.ts";
import { modelFor } from "./default-models.ts";
import { drawPicture } from "./group-draw.ts";
import { currentCards, type ModelRow } from "./model-takes.ts";
import { smallPicture } from "./group-picture.ts";
import { updateGroup, type Group } from "./group-store.ts";
import { t } from "./i18n/index.ts";

// the side panel is handed no connection of its own: the open room, which is beside it, says which it is
let engine: Connection | undefined;
export const rememberEngine = (connection: Connection) => {
  engine = connection;
};

/** The groups whose icon is being drawn: it goes on while the panel is closed, and once at a time. */
let drawing: ReadonlySet<string> = new Set();
const listeners = new Set<() => void>();
const subscribe = (fn: () => void) => {
  listeners.add(fn);
  return () => void listeners.delete(fn);
};
function mark(id: string, on: boolean) {
  const next = new Set(drawing);
  if (on) next.add(id);
  else next.delete(id);
  drawing = next;
  listeners.forEach((fn) => fn());
}
export const useDrawingIcon = (id: string) =>
  useSyncExternalStore(subscribe, () => drawing.has(id));

// the words the image model reads, not words on the screen
export const iconPrompt = (group: Pick<Group, "name" | "about">) =>
  [
    "A simple flat app icon, one centred symbol on a plain solid background, no text, no letters.",
    group.name && `It stands for a team called "${group.name}".`,
    group.about && `What the team does: ${group.about}`,
  ]
    .filter(Boolean)
    .join(" ");

/** The model that would draw a group's icon here. */
export const iconArtist = <M extends ModelRow>(models: readonly M[]) => {
  if (!engine) return undefined;
  const { model, gone } = modelFor(
    engine.baseUrl,
    "icon",
    models,
    currentCards(),
  );
  if (gone) sayGone(gone);
  return model;
};

/** Draw a group's icon with an image model and keep it as a chosen picture is kept. */
export async function drawIcon(
  model: { id: string; loaded: boolean },
  group: Group,
) {
  if (!engine || drawing.has(group.id)) return;
  const connection = engine;
  mark(group.id, true);
  const waiting = toast.loading(t("groups.icon.drawing"));
  try {
    const url = await drawPicture(connection, model, iconPrompt(group), {
      size: "512x512",
    });
    const picture = await smallPicture(
      new File([imageBlob(url)], "icon.png", { type: "image/png" }),
    );
    updateGroup(group.id, (g) => ({ ...g, picture, icon: undefined }));
    toast.success(t("groups.icon.done.toast"));
  } catch (error) {
    toast.error(
      t("groups.icon.drawFailed"),
      error instanceof ApiError ? error.publicMessage : undefined,
    );
  } finally {
    toast.dismiss(waiting);
    mark(group.id, false);
  }
}
