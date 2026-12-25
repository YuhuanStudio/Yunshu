import type zh from "../zh-TW/parts.ts";
import type { Shape } from "../../types.ts";

const parts: Shape<typeof zh> = {
  "adminKey.title": "An admin key is needed",
  "adminKey.field": "Admin key",
  "adminKey.submit": "Send",
  "adminKey.cancel": "Cancel",
  "adminKey.body":
    "The server does not allow this with the connection's current access. Paste an admin key or the server's access token. This browser tab keeps it until it is refused or the connection changes.",
  "adminKey.runHere":
    "To make a key, run this in Terminal on this Mac (the one with the server):",
  "adminKey.runThere":
    "The server runs on another Mac. Run this in Terminal on the Mac with the server, not on this computer:",
  "adminKey.engine": "Engine: {url}",
  "adminKey.why.unknown":
    "The server does not know this key: it may be mistyped, deleted, or made for another server.",
  "adminKey.why.scope":
    "This key works but has no admin scope. Make one with the command above.",
  "adminKey.why.disabled": "This key is disabled.",
  "adminKey.why.expired": "This key has expired.",
  "adminKey.why.locked":
    "The server cannot read its key file, so it accepts no key. Repair it on the Mac with the server.",
  "adminKey.why.throttled":
    "Too many failed tries from this computer, and this one was not accepted either. Wait a minute, then try a correct key.",
  "adminKey.why.origin":
    "This page's address differs from the one it writes to, so the server refuses it. Open the console from its own address.",
  "adminKey.why.noauth":
    "This server has no key or token set, so it takes this request only from its own Mac, whatever key is sent. Make a key on that Mac first; with a key set, it is accepted from here.",
  "adminKey.why.other": "The server refused this request.",
  "leftOut.title": "Not listed ({n})",
  "leftOut.reason.missing": "the folder is gone",
  "leftOut.reason.incomplete": "the download is not finished",
  "leftOut.reason.weights_only":
    "weights without a config (a LoRA, a ControlNet or another part)",
  "leftOut.reason.part": "a part of an image pipeline",
  "leftOut.reason.drafter": "a drafter: it runs inside its target model",
  "leftOut.reason.encoder": "an encoder: it writes no text",
  "leftOut.reason.alias": "the same weights as a listed model",
};
export default parts;
