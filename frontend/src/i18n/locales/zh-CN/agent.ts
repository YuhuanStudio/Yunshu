import type zh from "../zh-TW/agent.ts";
import type { Shape } from "../../types.ts";

const agent: Shape<typeof zh> = {
  harness: "代理程序",
  project: "项目",
  notInstalled: "未安装",
  autoEdits: "本次自动允许编辑",
  start: "开始",
  close: "结束",
  searchedPath: "搜索路径：{path}。",
  installHint:
    "{name} 未安装。要用请自行安装：{command}（控制台不会自动安装）。",
  noRoots:
    "没有可用的工作目录。请在设置中把代理可以工作的目录列入 YUNSHU_AGENT_ROOTS（当前：{roots}）。",
  "empty.title": "让编程代理帮你改项目",
  "empty.body":
    "选一个项目后开始，再说明要做什么。文件写入与命令都会先请你允许，任何设备都能回答或取消。",
  placeholder: "说明要做的事",
  placeholderIdle: "先选好代理与项目，点“开始”",
  send: "发送",
  cancel: "取消",
  thinking: "思考过程",
  thought: "思考完成",
  toolCalls: "{n} 次工具调用",
  "status.running": "处理中",
  "status.waiting": "等你允许",
  "verb.edit": "编辑",
  "verb.write": "写入",
  "verb.bash": "运行",
  "verb.read": "读取",
  "verb.grep": "搜索",
  "verb.glob": "查找文件",
  "verb.find": "查找",
  "verb.ls": "列出",
  "verb.other": "工具",
  "approval.shell": "命令",
  "approval.edit": "编辑",
  "approval.other": "动作",
  "approval.allow": "允许",
  "approval.deny": "拒绝",
  "approval.allowEdits": "本次允许编辑",
  "approval.allowed": "已允许",
  "approval.allowedEdits": "已允许（本次编辑）",
  "approval.denied": "已拒绝",
};
export default agent;
