import type zh from "../zh-TW/common.ts";
import type { Shape } from "../../types.ts";

const common: Shape<typeof zh> = {
  "capsule.offline": "Offline {t}",
  "capsule.retryIn": "retry in {s}s",
  "capsule.retryNow": "retrying",
  "capsule.enterToken": "Enter token",
  retry: "Retry",
  configure: "Connection settings",
  lastOk: "Last connected at {time}; the last data is kept below.",
  "drop.wrongType": "This kind of file is not accepted",
  "drop.dismiss": "Dismiss {name}",
  "drop.list": "Files",
  details: "Details",
  copy: "Copy",
  copied: "Copied",
  copyFailed: "Could not write to the clipboard",
  "language.label": "Language",
  sentenceGap: " ",
  offlineSince: "Engine offline since {time}, for {t}.",
  retryIn: "Retrying in {s} s.",
  engineMessage: "The engine said: {message}",
  retrying:
    "Temporarily unable to update; showing the last reading, retrying automatically",
  staleAt: "Data as of {time}",
  pausedAsOf: "Paused for a measurement · as of {time}",
  waitingAsOf: "Engine restarting · as of {time}",
  "unlock.placeholder": "Paste the access token",
  "unlock.label": "Unlock key",
  "unlock.remember": "Remember on this device",
  "unlock.submit": "Unlock",
  "outage.restarting": "Engine restarting…",
  "outage.switching": "Switching to {engine}",
  "outage.following": "Following the newest running engine; history is kept.",
  "outage.wasUp": "Was up {up}.",
  "outage.backIn": "Usually back in about {s}.",
  "outage.longer": "Taking longer than the usual {usual}.",
  "outage.waiting": "Waiting {s} so far.",
  "outage.downTitle": "No engine has answered for {s}",
  "outage.downEngines":
    "Engines the console knows: {engines}. Start one, or check the connection settings.",
  "outage.downNone":
    "No engine was found. Start a Yunshu engine; the console reconnects by itself.",
  "outage.unknownState": "unknown",
  "outage.paused": "Console paused for a measurement",
  "outage.pausedWhy": "It sends nothing to any engine meanwhile ({reason}); data resumes by itself.",
};
export default common;
