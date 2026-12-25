import type zh from "../zh-TW/adminKey.ts";
import type { Shape } from "../../types.ts";

const adminKey: Shape<typeof zh> = {
  "title": "需要管理员密钥",
  "field": "管理员密钥",
  "submit": "发送",
  "cancel": "取消",
  "body": "服务器不允许当前连接的权限做这件事。请粘贴管理员密钥，或服务器的访问令牌。这个浏览器标签页会保留它，直到被拒绝或连接变更为止。",
  "runHere": "要创建密钥，请在这台 Mac（运行服务器的这台）的终端执行：",
  "runThere": "服务器在另一台 Mac 上。请在运行服务器的那台 Mac 的终端执行，而不是在这台电脑上：",
  "engine": "引擎：{url}",
  "why.unknown": "服务器不认识这把密钥：可能贴错、已删除，或是另一台服务器的密钥。",
  "why.scope": "这把密钥有效，但没有 admin 权限。请用上面的命令创建一把。",
  "why.disabled": "这把密钥已停用。",
  "why.expired": "这把密钥已过期。",
  "why.locked": "服务器读不到密钥文件，因此不接受任何密钥。请在运行服务器的 Mac 上修复。",
  "why.throttled": "这台电脑失败次数过多，而且这次的密钥也没有通过。请等一分钟，再用正确的密钥。",
  "why.origin": "这个页面的地址与它写入的地址不同，因此服务器拒绝。请从控制台本身的地址打开。",
  "why.noauth": "这台服务器没有设置任何密钥或令牌，因此无论发送什么密钥，都只接受它本机的这类请求。请先在那台 Mac 上创建密钥；有了密钥之后，这里就会被接受。",
  "why.other": "服务器拒绝了这个请求。",
};
export default adminKey;
