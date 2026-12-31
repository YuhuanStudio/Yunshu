import { localStore } from "./local-store.ts";

export type AgentMode = "build" | "plan";

/** What General keeps for chats and the agent, in this browser. */
export interface ChatPrefs {
  titles: boolean;
  notify: boolean;
  agentMode: AgentMode;
  /** Simplified Chinese in answers and transcripts is shown in Taiwan's Traditional wording. */
  taiwan?: boolean;
  /** For the agent, sent when a session starts; absent in what was kept before these existed. */
  maxSteps?: number;
  sandbox?: boolean;
  subagents?: boolean;
  projectMap?: boolean;
}

const DEFAULTS: ChatPrefs = {
  titles: false,
  notify: false,
  agentMode: "build",
  taiwan: false,
};

export const agentSettings = (p: ChatPrefs) => ({
  max_steps: p.maxSteps ?? 50,
  sandbox: p.sandbox ?? false,
  subagents: p.subagents ?? true,
  project_map: p.projectMap ?? true,
});

export const chatPrefs = localStore<ChatPrefs>(
  "yunshu.console.chatPrefs",
  DEFAULTS,
  (v): v is ChatPrefs => {
    const p = v as Partial<ChatPrefs> | null;
    return (
      !!p &&
      typeof p.titles === "boolean" &&
      typeof p.notify === "boolean" &&
      (p.agentMode === "build" || p.agentMode === "plan")
    );
  },
);
