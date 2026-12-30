import { localStore } from "./local-store.ts";
import { listOf } from "./list-of.ts";

/** Ways of working the person wrote down; a chat takes one with "/". */
export interface Skill {
  id: string;
  name: string;
  about: string;
  text: string;
  on?: boolean;
}
export const skills = localStore<Skill[]>(
  "yunshu.console.skills",
  [],
  listOf<Skill>("id", "name", "about", "text"),
);
