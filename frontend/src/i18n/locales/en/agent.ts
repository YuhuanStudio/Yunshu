import type zh from "../zh-TW/agent.ts";
import type { Shape } from "../../types.ts";

const agent: Shape<typeof zh> = {
  harness: "Agent",
  project: "Project",
  notInstalled: "not installed",
  autoEdits: "Auto-allow edits this session",
  start: "Start",
  close: "End",
  searchedPath: "Searched PATH: {path}.",
  installHint:
    "{name} is not installed. Install it yourself to use it: {command} (the console never installs anything).",
  noRoots:
    "No workspace directory exists. List the directories the agent may work in under YUNSHU_AGENT_ROOTS in the settings (now: {roots}).",
  "empty.title": "Let a coding agent work on your project",
  "empty.body":
    "Pick a project and start, then say what to do. File writes and commands ask first; any device can answer or cancel.",
  placeholder: "Say what to do",
  placeholderIdle: "Pick an agent and a project, then press Start",
  send: "Send",
  cancel: "Cancel",
  thinking: "Thinking",
  thought: "Thought",
  toolCalls: "{n} tool calls",
  "status.running": "Working",
  "status.waiting": "Waiting for you",
  "verb.edit": "Edit",
  "verb.write": "Write",
  "verb.bash": "Run",
  "verb.read": "Read",
  "verb.grep": "Search",
  "verb.glob": "Find files",
  "verb.find": "Find",
  "verb.ls": "List",
  "verb.other": "Tool",
  "approval.shell": "command",
  "approval.edit": "edit",
  "approval.other": "action",
  "approval.allow": "Allow",
  "approval.deny": "Deny",
  "approval.allowEdits": "Allow edits this session",
  "approval.allowed": "Allowed",
  "approval.allowedEdits": "Allowed (edits this session)",
  "approval.denied": "Denied",
};
export default agent;
