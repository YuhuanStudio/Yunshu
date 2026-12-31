import { createContext } from "react";
import type { Connection } from "../api";
import type { Engine } from "../ui";

/** The engine this window is talking to, for the sections that act on it. */
export const SettingsEngine = createContext<{
  connection: Connection;
  engine: Engine;
} | null>(null);
