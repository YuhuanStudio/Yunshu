import { createRequire } from "node:module"; import { mkdirSync } from "node:fs";
// the picture of README "How it is built": node scripts/docs/architecture_picture.mjs OUT_DIR, then PNG to lossless WebP
const r=createRequire(new URL("../../frontend/package.json",import.meta.url)); const {chromium}=r("@playwright/test");
const W={
 en:{lang:"en",br:["Your browser","Mac, phone, tablet"],ap:["Your apps and agents","OpenAI, Anthropic, Gemini, Ollama"],wb:["Workbench","port 8100","Conversations · Projects · Agents · Studio · Notes · Groups"],en:["Engine","port 8000"],sv:["Services","APIs · MCP tools · web search · files · keys"],co:["Models at work","language · vision · speech · pictures · video"],ca:["Scheduling, cache, memory","MLX on Metal"],mac:"Your Mac"},
 "zh-TW":{lang:"zh-TW",br:["你的瀏覽器","Mac、手機、平板"],ap:["你的程式與代理","OpenAI、Anthropic、Gemini、Ollama"],wb:["工作台","連接埠 8100","對話 · 專案 · 代理 · 生成 · 筆記 · 群組"],en:["引擎","連接埠 8000"],sv:["服務","API · 工具與 MCP · 網路搜尋 · 檔案 · 金鑰"],co:["執行模型","語言 · 視覺 · 語音 · 圖片 · 影片"],ca:["排程、快取、記憶體","MLX 與 Metal"],mac:"你的 Mac"},
 "zh-CN":{lang:"zh-CN",br:["你的浏览器","Mac、手机、平板"],ap:["你的程序与代理","OpenAI、Anthropic、Gemini、Ollama"],wb:["工作台","端口 8100","对话 · 项目 · 代理 · 生成 · 笔记 · 群组"],en:["引擎","端口 8000"],sv:["服务","API · 工具与 MCP · 网络搜索 · 文件 · 密钥"],co:["运行模型","语言 · 视觉 · 语音 · 图片 · 视频"],ca:["调度、缓存、内存","MLX 与 Metal"],mac:"你的 Mac"}};
const page=(w,d)=>`<!doctype html><html lang="${w.lang}"><style>
*{box-sizing:border-box;margin:0}body{width:880px;font-family:-apple-system,"PingFang ${w.lang==="zh-CN"?"SC":"TC"}",sans-serif;background:transparent;color:${d?"#f4f4f5":"#18181b"};padding:8px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:24px}.c{border:1px solid ${d?"#2e2e33":"#e4e4e7"};border-radius:20px;background:${d?"#18181b":"#fff"};padding:20px 24px}
.t{font-size:25px;font-weight:600;letter-spacing:-.01em}.s{font-size:19px;color:${d?"#a1a1aa":"#63636b"};margin-top:6px;line-height:1.45}
.mac{border:1px solid ${d?"#2e2e33":"#e4e4e7"};border-radius:28px;background:${d?"#111114":"#f7f7f8"};padding:20px 24px 24px}.lab{font-size:18px;color:${d?"#a1a1aa":"#63636b"};margin-bottom:14px;font-weight:500}
.p{font-size:17px;font-weight:500;color:${d?"#a1a1aa":"#63636b"};font-variant-numeric:tabular-nums}.h{display:flex;justify-content:space-between;align-items:baseline}
.in{display:grid;gap:12px;margin-top:16px}.in .c{border-radius:14px;padding:14px 18px;background:${d?"#1f1f23":"#fafafa"}}.in .t{font-size:21px}.in .s{font-size:18px;margin-top:3px}
svg{display:block;width:100%;height:54px;overflow:visible}path{stroke:${d?"#71717a":"#a1a1aa"};stroke-width:2;fill:none;stroke-linecap:round;stroke-linejoin:round}
</style><body><div class="row"><div class="c"><div class="t">${w.br[0]}</div><div class="s">${w.br[1]}</div></div><div class="c"><div class="t">${w.ap[0]}</div><div class="s">${w.ap[1]}</div></div></div>
<svg viewBox="0 0 864 54"><path d="M210 4V48M203 41l7 7 7-7"/><path d="M654 4V48M647 41l7 7 7-7"/></svg>
<div class="mac"><div class="lab">${w.mac}</div><div style="display:grid;grid-template-columns:1fr 52px 1.6fr;align-items:center">
<div class="c" style="align-self:stretch;display:flex;flex-direction:column"><div class="h"><div class="t">${w.wb[0]}</div><div class="p">${w.wb[1]}</div></div><div class="s" style="margin-top:18px;flex:1;display:flex;flex-direction:column;justify-content:space-between;font-size:20px">${w.wb[2].split(" · ").map(x=>`<div>${x}</div>`).join("")}</div></div>
<svg viewBox="0 0 52 54" style="height:54px"><path d="M8 27H44M37 20l7 7-7 7"/></svg>
<div class="c"><div class="h"><div class="t">${w.en[0]}</div><div class="p">${w.en[1]}</div></div><div class="in"><div class="c"><div class="t">${w.sv[0]}</div><div class="s">${w.sv[1]}</div></div><div class="c"><div class="t">${w.co[0]}</div><div class="s">${w.co[1]}</div></div><div class="c"><div class="t">${w.ca[0]}</div><div class="s">${w.ca[1]}</div></div></div></div>
</div></div></body></html>`;
const b=await chromium.launch(); const O=process.argv[2];
for (const [l,w] of Object.entries(W)) for (const d of [0,1]) { const p=await b.newPage({viewport:{width:880,height:600},deviceScaleFactor:2}); await p.setContent(page(w,d)); await p.waitForTimeout(200);
 mkdirSync(`${O}/${l}`,{recursive:true}); await p.locator("body").screenshot({omitBackground:true,path:`${O}/${l}/architecture-${d?"dark":"light"}.png`}); await p.close(); }
await b.close();
