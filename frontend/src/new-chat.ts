/**
 * A new chat was asked for. Said in the same step as the key press, before the address changes: on a long
 * chat the change takes a while to open, and the box has to be empty by then, or what is typed meanwhile
 * is wiped with the old chat's words.
 */
export const NEW_CHAT_ASKED = "yunshu-new-chat";
export const askedForNewChat = () => dispatchEvent(new Event(NEW_CHAT_ASKED));
