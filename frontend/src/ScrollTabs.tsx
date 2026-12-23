import { useEffect, useRef, type ComponentProps } from "react";
import { NavTabs } from "@yuhuanowo/yunui";
import { useLocale } from "./i18n/index.ts";

/**
 * YunUI's NavTabs, with the active tab brought into view when the row is wider than the screen: on a phone the
 * page a tab belongs to could be open while the tab itself was out of sight. (Belongs in NavTabs: proposed for
 * YunUI.)
 */
export function ScrollTabs(props: ComponentProps<typeof NavTabs>) {
  const box = useRef<HTMLDivElement>(null);
  const locale = useLocale();
  useEffect(() => {
    const show = () => {
      const nav = box.current?.querySelector("nav");
      const tab = nav?.querySelector<HTMLElement>(".nav-tab.active");
      if (!nav || !tab || nav.scrollWidth <= nav.clientWidth) return;
      // the row alone scrolls: scrollIntoView would move the page too
      nav.scrollLeft = tab.offsetLeft - (nav.clientWidth - tab.offsetWidth) / 2;
    };
    show();
    // labels change width when the web font arrives
    const frame = requestAnimationFrame(show);
    void document.fonts?.ready.then(show);
    return () => cancelAnimationFrame(frame);
    // only when the page or the language changes: a row the reader swiped is left where it is
  }, [props.activeKey, props.tabs.length, locale]);
  return (
    <div ref={box} className="min-w-0">
      <NavTabs {...props} />
    </div>
  );
}
