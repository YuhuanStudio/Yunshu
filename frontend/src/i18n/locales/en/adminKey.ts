import type zh from "../zh-TW/adminKey.ts";
import type { Shape } from "../../types.ts";

const adminKey: Shape<typeof zh> = {
  "title": "An admin key is needed",
  "field": "Admin key",
  "submit": "Send",
  "cancel": "Cancel",
  "body": "The server does not allow this with the connection's current access. Paste an admin key or the server's access token. This browser tab keeps it until it is refused or the connection changes.",
  "runHere": "To make a key, run this in Terminal on this Mac (the one with the server):",
  "runThere": "The server runs on another Mac. Run this in Terminal on the Mac with the server, not on this computer:",
  "engine": "Engine: {url}",
  "why.unknown": "The server does not know this key: it may be mistyped, deleted, or made for another server.",
  "why.scope": "This key works but has no admin scope. Make one with the command above.",
  "why.disabled": "This key is disabled.",
  "why.expired": "This key has expired.",
  "why.locked": "The server cannot read its key file, so it accepts no key. Repair it on the Mac with the server.",
  "why.throttled": "Too many failed tries from this computer, and this one was not accepted either. Wait a minute, then try a correct key.",
  "why.origin": "This page's address differs from the one it writes to, so the server refuses it. Open the console from its own address.",
  "why.noauth": "This server has no key or token set, so it takes this request only from its own Mac, whatever key is sent. Make a key on that Mac first; with a key set, it is accepted from here.",
  "why.other": "The server refused this request.",
};
export default adminKey;
