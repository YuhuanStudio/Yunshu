import { runViewTransition } from "@yuhuanowo/yunui";

/**
 * The stock YunUI ThemeToggle calls next-themes' setTheme from its own click handler, so the console's cross-fade
 * cannot wrap that call. The capture-phase click on an item of the open theme dropdown is held back and replayed inside
 * YunUI's view transition (the update is flushed synchronously, so the class changes in the new snapshot, not before).
 */
export function installThemeTransition(): () => void {
  let replaying = false;
  const onClick = (e: MouseEvent) => {
    const item = (e.target as Element | null)?.closest<HTMLElement>(
      ".dropdown-item",
    );
    if (
      replaying ||
      !item ||
      !document.querySelector('[data-theme-toggle] [aria-expanded="true"]')
    )
      return;
    e.stopPropagation();
    e.preventDefault();
    void runViewTransition(() => {
      replaying = true;
      try {
        item.click();
      } finally {
        replaying = false;
      }
    }, "theme");
  };
  document.addEventListener("click", onClick, true);
  return () => document.removeEventListener("click", onClick, true);
}

export const THEME_COLOR: Record<string, string> = {
  light: "#f7f7f8",
  dark: "#0b0b0d",
  "true-black": "#000000",
};
