import type zh from "../zh-TW/requests-shell.ts";
import type { Shape } from "../../types.ts";

/** The requests strings that stand outside the engine's pages too: loaded with the shell. The rest is requests.ts. */
const requests: Shape<typeof zh> = {
  "outcome.completed": "完成",
  "outcome.cancelled": "已取消",
  "outcome.error": "错误",
  "recent.loadFailed": "无法获取完成记录",
  "trace.prefillProgress": "预填充进度",
  "list.moreActions": "更多操作",
  "finish.stop": "自然结束",
  "finish.end_turn": "自然结束",
  "finish.length": "达到长度上限",
  "finish.max_tokens": "达到长度上限",
  "finish.tool_calls": "调用工具",
  "finish.tool_use": "调用工具",
  "finish.function_call": "调用工具",
  "finish.stop_sequence": "遇到停止序列",
  "finish.content_filter": "内容过滤",
  "finish.memory_limit": "内存上限",
  "finish.cancel": "已取消",
  "finish.cancelled": "已取消",
  "finish.pause_turn": "回合暂停",
  "finish.refusal": "模型拒绝",
  "finish.error": "发生错误",
  "finish.timeout": "超时",
};
export default requests;
