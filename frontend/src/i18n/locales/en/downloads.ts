import type zh from "../zh-TW/downloads.ts";
import type { Shape } from "../../types.ts";

const downloads: Shape<typeof zh> = {
  title: "Downloads",
  description:
    "Fetch models from Hugging Face; finished ones appear in the Models library.",
  unsupportedTitle: "This engine version has no download manager",
  unsupportedDescription:
    "Upgrade the engine to download models here; for now use Import model in the Models library.",
  "add.title": "Add a download",
  "add.description":
    "Enter a repository; leave the revision and patterns empty to get the whole model.",
  "hub.label": "Find on Hugging Face",
  "hub.placeholder": "Search by name, for example qwen3 4b",
  "hub.none": "Nothing found for this search.",
  "hub.failed": "The hub could not be searched.",
  "hub.downloads": "{n, plural, one {{n} download} other {{n} downloads}}",
  "hub.likes": "{n, plural, one {{n} like} other {{n} likes}}",
  "add.repo": "Repository",
  "add.repoInvalid": "Use the form org/name.",
  "add.revision": "Revision (branch or tag)",
  "add.patterns": "File patterns",
  "add.patternsHint":
    "Comma-separated, for example only the weights and config; empty means every file.",
  "add.start": "Start download",
  "add.checking": "Checking space",
  "add.needRepo": "Enter a valid repository first.",
  "add.free": "Free space for models",
  "disk.title": "Not enough disk space",
  "disk.body":
    "Needs {needed} but only {free} is free. Free some space or choose a smaller quantization.",
  details: "Details",
  offlineReason: "The engine is offline; downloads are unavailable.",
  busyReason: "Another download is being submitted.",
  "col.repo": "Repository",
  "col.state": "State",
  "col.progress": "Progress",
  "col.speed": "Speed",
  "col.files": "Files",
  "col.actions": "Actions",
  pause: "Pause",
  first: "Download next",
  "state.paused": "Paused",
  "state.queuedAt": "Queued, number {n}",
  "state.queued": "Queued",
  "state.running": "Downloading",
  "state.done": "Done",
  "state.failed": "Failed",
  "state.cancelled": "Cancelled",
  cancel: "Cancel",
  resume: "Resume",
  openModel: "Open model",
  progressAria: "Download progress for {repo}",
  rateTitle: "Average speed over the last seconds",
  eta: "{time} left",
  alreadyPresent: "The model is already on disk; nothing was downloaded.",
  presentNow: "{repo} is already on disk; nothing to download.",
  notRegistered:
    "Downloaded but not registered yet; it is picked up after an engine restart.",
  emptyTitle: "No downloads yet",
  emptyDescription: "Downloads you add show their progress here.",
  loadingTitle: "Loading",
  dir: "Models directory",
  pollError: "Download status is unavailable right now; showing the last data.",
  "fit.size": "{size} to download · {free} free on disk",
  "fit.noDisk":
    "{size} to download needs {needed} of disk; only {free} is free",
  "fit.fits": "Fits this Mac",
  "fit.tight": "Tight on this Mac: little memory left for long prompts",
  "fit.wont_fit": "Too large for this Mac",
  "fit.weights": "weights {weights}, memory {memory}",
  "fit.close": "Close",
  "fit.confirmTitle": "This model does not fit this Mac",
  "fit.confirmBody":
    "{repo} can be downloaded, but it is not expected to load here.",
  "fit.keep": "Don't download",
  "fit.anyway": "Download anyway",
  "failure.access":
    "A Hugging Face token with access is needed for this download.",
  "failure.missing": "The repository or file was not found.",
  "failure.disk": "Not enough disk space.",
  "failure.network":
    "The connection was lost. The download can go on from where it stopped.",
  "failure.unknown": "The download failed.",
};

export default downloads;
