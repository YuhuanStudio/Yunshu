import type zh from "../zh-TW/projects.ts";
import type { Shape } from "../../types.ts";

const projects: Shape<typeof zh> = {
  search: "Search projects",
  clearSearch: "Clear search",
  noMatch: "No project matches “{query}”",
  emptyHelp: "Keep a folder path, a description and instructions together.",
  more: "More",
  pin: "Pin",
  unpin: "Unpin",
  edit: "Edit",
  remove: "Remove",
  removeTitle: "Remove “{name}”?",
  removeHelp:
    "Its description and instructions are deleted from this browser. Files in the folder are not touched.",
  newChat: "New chat in this project",
  branch: "Git branch",
  chatCount: "{count, plural, one {# conversation} other {# conversations}}",
  noChats: "No conversations yet",
  now: "Just now",
  back: "All projects",
  chats: "Conversations",
  instructions: "Instructions",
  instructionsNote:
    "Kept in this browser and sent first in this project’s conversations.",
  instructionsPlaceholder:
    "For example: answer briefly and write code in TypeScript.",
  noInstructions: "No instructions yet",
  save: "Save",
  editTitle: "Edit project",
  formHelp: "Projects are kept in this browser only.",
  aboutPlaceholder: "What is this project for?",
  pathHint: "A browser cannot pick a folder, so type its path.",
  pathPlaceholder: "~/projects/website",
  missing: "Project not found",
  missingHelp: "It may have been removed, or made in another browser.",
  recentFolders: "Recent folders",
  addFolder: "Add",
  copyPath: "Copy path",
  copied: "Path copied",
  copyFailed: "Could not copy",
  showAll: "Show all {count}",
  showLess: "Show less",
  start: "Start a new conversation…",
  startNote: "Conversations started here belong to this project.",
  groups: "Groups working in this folder",
};
export default projects;
