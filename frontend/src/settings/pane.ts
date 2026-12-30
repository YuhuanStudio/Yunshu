import { createContext } from "react";

/** The whole content area of the settings window, for a page that is not one column (cloud models). */
export const SettingsPane = createContext<HTMLElement | null>(null);
