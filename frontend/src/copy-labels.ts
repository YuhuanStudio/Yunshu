import { t } from "./i18n/index.ts";

/** YunUI's copy controls say their words in the console's language; `copy` names what is copied. */
export const copyLabels = (copy: string = t("common.copy")) => ({
  copy,
  copied: t("common.copied"),
  failed: t("common.copyFailed"),
});

/** The words of the folded raw error that Alert, StateMessage and EmptyState take as `details`. */
export const detailsLabels = () => ({
  details: t("common.details"),
  ...copyLabels(),
});

/** The words of YunUI's sound and video players; the players have no words of their own but English ones. */
export const playerLabels = () => ({
  play: t("common.player.play"),
  pause: t("common.player.pause"),
  seek: t("common.player.seek"),
  download: t("common.player.download"),
  error: t("common.player.error"),
  player: t("common.player.player"),
  mute: t("common.player.mute"),
  unmute: t("common.player.unmute"),
  volume: t("common.player.volume"),
  speed: t("common.player.speed"),
  captions: t("common.player.captions"),
  captionsOff: t("common.player.captionsOff"),
  pictureInPicture: t("common.player.pictureInPicture"),
  exitPictureInPicture: t("common.player.exitPictureInPicture"),
  fullScreen: t("common.player.fullScreen"),
  exitFullScreen: t("common.player.exitFullScreen"),
  loading: t("common.player.loading"),
  retry: t("common.player.retry"),
});

/** A long value of a DetailRow is folded, with a word to open it. */
export const rowLabels = () => ({
  ...copyLabels(),
  showAll: t("common.showAll"),
  showLess: t("common.showLess"),
});
