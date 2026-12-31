import { StrictMode } from "react";
import { ThemeProvider } from "next-themes";
import { exposePushStats, setPushEnabled } from "./push.ts";
import { createRoot } from "react-dom/client";
import App from "./App";
import { bringOver } from "./move-origin.ts";
import "katex/dist/katex.min.css";
import "@yuhuanowo/yunui/content.css";
import "./styles.css";
import { applyLook } from "./look.ts";
import { initI18n } from "./i18n/index.ts";
import { installStaleBuildReload } from "./lazy-page";
import { keepTyped } from "./typed-guard.ts";

// before anything else listens
keepTyped();
applyLook();
installStaleBuildReload();
exposePushStats();
// `?push=0`: poll like the previous console (A/B measurements, and a way out if a proxy mangles streams).
if (new URLSearchParams(location.search).get("push") === "0")
  setPushEnabled(false);

// The detected language loads before the first paint, so nothing flashes in another one.
void bringOver()
  .catch(() => {})
  .then(() => (applyLook(), initI18n()))
  .then(() =>
    createRoot(document.getElementById("root")!).render(
      <StrictMode>
        {/* The one source of the theme: the class on <html> (light, dark, true-black), the choice (incl. system) in
          localStorage under the key the console has always used, so an old "dark" / "light" is read as is. The
          pre-paint script in index.html applies the same choice before this runs; color-scheme is declared in
          styles.css for all three. */}
        <ThemeProvider
          attribute="class"
          themes={["light", "dark", "true-black"]}
          defaultTheme="system"
          enableSystem
          enableColorScheme={false}
          storageKey="yunshu.console.theme"
        >
          <App />
        </ThemeProvider>
      </StrictMode>,
    ),
  );
