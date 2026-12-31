import { useEffect, useState, type RefObject } from "react";

/** The conversation beside the panel keeps at least this much. */
const CHAT = 360;

export interface Room {
  /** Width left for the panel once the conversation and the other side panel have theirs. */
  free: number;
  /** What the other side panel takes at the right; an overlaid panel stays clear of it. */
  beside: number;
  /** Where the content area starts and how wide it is, for laying the panel over it. */
  left: number;
  width: number;
}

export function useRoom(panel: RefObject<HTMLElement | null>): Room {
  const [room, setRoom] = useState<Room>({
    free: Infinity,
    beside: 0,
    left: 0,
    width: 0,
  });
  useEffect(() => {
    const parent = panel.current?.parentElement;
    if (!parent) return;
    const measure = () => {
      const box = parent.getBoundingClientRect();
      const other = parent.querySelector<HTMLElement>(
        "[data-testid=inspector]",
      );
      const beside = other?.offsetWidth ?? 0;
      const next = {
        free: Math.round(box.width - beside - CHAT),
        beside,
        left: Math.round(box.left),
        width: Math.round(box.width),
      };
      setRoom((now) =>
        now.free === next.free &&
        now.beside === next.beside &&
        now.left === next.left &&
        now.width === next.width
          ? now
          : next,
      );
    };
    const sized = new ResizeObserver(measure);
    sized.observe(parent);
    const changed = new MutationObserver(measure);
    changed.observe(parent, { childList: true });
    return () => {
      sized.disconnect();
      changed.disconnect();
    };
  }, [panel]);
  return room;
}
