import { useEffect, useRef } from "react";

/** Esc stops what is running, unless a menu or a dialog has the key. */
export function useEscStop(running: () => boolean, stop: () => void) {
  const now = useRef({ running, stop });
  now.current = { running, stop };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.key !== "Escape" ||
        !now.current.running() ||
        e.defaultPrevented ||
        document.querySelector('[role="dialog"], [role="menu"]')
      )
        return;
      now.current.stop();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
}
