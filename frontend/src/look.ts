import type {
  YunUIPalette,
  YunUIThemePresetName,
} from "@yuhuanowo/yunui/theme";

/** What the user chose about YunUI's look, beside light and dark (next-themes owns those). Kept in this browser. */
export interface Look {
  preset: YunUIThemePresetName;
  /** The preset's colours, kept with it so that the start needs no table of presets. Null: monochrome. */
  colours: Record<"brand" | "accent" | "neutral", YunUIPalette> | null;
  /** Null: the preset's own. */
  brand: YunUIPalette | null;
  neutral: YunUIPalette | null;
  motion: "full" | "calm" | "off";
  /** YunUI's own sizes, or its compact scale everywhere (the engine's pages always use that). */
  scale: "normal" | "compact";
  /** Speed, tokens and time beside a reply. */
  stats: boolean;
  /** Places taken out of the sidebar. */
  hidden: string[];
}
const KEY = "yunshu.console.look";
export const DEFAULT_LOOK: Look = {
  preset: "mono",
  colours: null,
  brand: null,
  neutral: null,
  motion: "full",
  scale: "normal",
  stats: true,
  hidden: [],
};
function read(): Look {
  try {
    const kept = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Look>;
    const look = { ...DEFAULT_LOOK, ...kept };
    if (!Array.isArray(look.hidden)) look.hidden = [];
    return look;
  } catch {
    return DEFAULT_LOOK;
  }
}
let look = read();
const listeners = new Set<() => void>();
export const getLook = () => look;
export const subscribeLook = (fn: () => void) => {
  listeners.add(fn);
  return () => void listeners.delete(fn);
};
/** Puts the choice on <html>: YunUI's tokens follow its attributes. Called before the first paint and on a change. */
export function applyLook() {
  const { colours, brand, neutral, motion, scale, stats } = look;
  const root = document.documentElement;
  const set = (key: string, value: string | null | undefined) => {
    if (value) root.dataset[key] = value;
    else delete root.dataset[key];
  };
  set("brand", brand ?? colours?.brand);
  set("accent", colours?.accent ?? brand);
  set("neutral", neutral ?? colours?.neutral);
  set("accentSource", brand || colours ? "brand" : null);
  root.dataset.motion = motion;
  root.dataset.stats = stats ? "on" : "off";
  if (scale === "compact") root.dataset.yunuiDensity = "compact";
  else delete root.dataset.yunuiDensity;
}
export function setLook(patch: Partial<Look>) {
  look = { ...look, ...patch };
  try {
    localStorage.setItem(KEY, JSON.stringify(look));
  } catch {
    /* a private window keeps it until it closes */
  }
  applyLook();
  listeners.forEach((fn) => fn());
}
