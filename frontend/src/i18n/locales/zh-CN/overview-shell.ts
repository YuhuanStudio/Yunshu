import type zh from "../zh-TW/overview-shell.ts";
import type { Shape } from "../../types.ts";

/** The overview strings that stand outside the engine's pages too: loaded with the shell. The rest is overview.ts. */
const overview: Shape<typeof zh> = {
  "fit.unknownSize": "大小未知，无法判断是否放得下",
  "fit.unknownFree": "未获取可用内存，无法判断是否放得下",
  "fit.no": "可能放不下：约需 {size} GB，系统可用 {free} GB",
  "fit.tight": "放得下，但余量很小：约需 {size} GB，系统可用 {free} GB",
  "fit.fits": "约需 {size} GB，系统可用 {free} GB，放得下",
  "health.reason.offline": "无法连接到引擎",
  "health.reason.unauthorized": "引擎拒绝了当前的密钥，暂时看不到状态",
  "health.reason.loadError": "模型加载失败：{error}",
  "health.reason.memory": "内存 {pct}%（{used} / {total} GB）",
  "health.reason.pressure": "系统内存压力偏高",
  "health.reason.swap": "交换空间 5 分钟内增加 {gb} GB",
  "health.reason.queueDepth": "{n} 个请求排队",
  "health.reason.oldestWait": "最久已等待 {s} 秒",
  "health.reason.errorRate": "近 5 分钟错误率 {pct}%（{n} 条）",
  "health.reason.fivexx": "近 5 分钟 {n} 条 5xx",
  "host.title": "本机",
  "host.age": "采样于 {n} 秒前",
  "host.stale": "数据已 {n} 秒没有更新",
  "host.noSample": "暂无采样",
  "host.sourceTip":
    "引擎每秒在本机采样（IOReport 与 HID 传感器，不需要 root），不是整机电表读数。",
  "host.unknownTip": "引擎没有上报这个值，展开“详细信息”可看原因。",
  "host.gpuClock": "GPU 频率",
  "host.die": "芯片温度",
  "host.thermal": "系统热限制",
  "host.thermalNormal": "正常",
  "host.thermalLimited": "受限 {pct}%",
  "host.thermalLimitedPlain": "受限",
  "prefill.cached": "缓存命中 {n} tokens",
  "prefill.computed": "已计算 {n} tokens",
  "prefill.value": "缓存 {cached} + 已计算 {done} / 共 {prompt} tokens",
  "prefill.valueNoCache": "已计算 {done} / 共 {prompt} tokens",
  "health.reason.servingPaused": "维护中，请求会先被拒绝，结束后恢复",
  "health.reason.servingLent":
    "{n, plural, =0 {这台 Mac 暂时借给一项测试，有请求进来就会恢复服务并回答} other {正在恢复服务，# 个请求在等}}",
};
export default overview;
