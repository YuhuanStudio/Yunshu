import type zh from "../zh-TW/parts.ts";
import type { Shape } from "../../types.ts";

const parts: Shape<typeof zh> = {
  "adminKey.title": "需要管理员密钥",
  "adminKey.field": "管理员密钥",
  "adminKey.submit": "发送",
  "adminKey.cancel": "取消",
  "adminKey.body":
    "服务器不允许当前连接的权限做这件事。请粘贴管理员密钥，或服务器的访问令牌。这个浏览器标签页会保留它，直到被拒绝或连接变更为止。",
  "adminKey.runHere":
    "要创建密钥，请在这台 Mac（运行服务器的这台）的终端执行：",
  "adminKey.runThere":
    "服务器在另一台 Mac 上。请在运行服务器的那台 Mac 的终端执行，而不是在这台电脑上：",
  "adminKey.engine": "引擎：{url}",
  "adminKey.why.unknown":
    "服务器不认识这把密钥：可能贴错、已删除，或是另一台服务器的密钥。",
  "adminKey.why.scope":
    "这把密钥有效，但没有 admin 权限。请用上面的命令创建一把。",
  "adminKey.why.disabled": "这把密钥已停用。",
  "adminKey.why.expired": "这把密钥已过期。",
  "adminKey.why.locked":
    "服务器读不到密钥文件，因此不接受任何密钥。请在运行服务器的 Mac 上修复。",
  "adminKey.why.throttled":
    "这台电脑失败次数过多，而且这次的密钥也没有通过。请等一分钟，再用正确的密钥。",
  "adminKey.why.origin":
    "这个页面的地址与它写入的地址不同，因此服务器拒绝。请从控制台本身的地址打开。",
  "adminKey.why.noauth":
    "这台服务器没有设置任何密钥或令牌，因此无论发送什么密钥，都只接受它本机的这类请求。请先在那台 Mac 上创建密钥；有了密钥之后，这里就会被接受。",
  "adminKey.why.other": "服务器拒绝了这个请求。",
  "leftOut.title": "未列出的项目（{n}）",
  "leftOut.reason.missing": "文件夹不在了",
  "leftOut.reason.incomplete": "下载没有完成",
  "leftOut.reason.weights_only":
    "只有权重、没有 config（LoRA、ControlNet 或其他部件）",
  "leftOut.reason.part": "图像管线的部件",
  "leftOut.reason.drafter": "drafter：只随目标模型运行",
  "leftOut.reason.encoder": "encoder：不生成文字",
  "leftOut.reason.alias": "与列表中另一个模型权重相同",
};
export default parts;
