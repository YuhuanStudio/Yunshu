/**
 * Everything "@" can call on, as one list: tools, connectors and their tools, coding agents, skills, notes, the
 * files of the conversation, and in a group its members. The picker ranks by label and id, so each id carries the
 * names in all three languages and the short ones. One list for the chat, groups, the agent page and a live call.
 */
import { createElement, type ReactNode } from "react";
import {
  AudioLines,
  BookMarked,
  Bot,
  Captions,
  Code2,
  Download,
  FileText,
  Globe,
  Image as ImageIcon,
  Pencil,
  Plug,
  User,
  Wrench,
} from "lucide-react";
import { t, tr } from "../i18n/index.ts";
import type { Mention } from "./attached.ts";

export interface MentionItem {
  id: string;
  label: string;
  group: string;
  keywords?: string[];
  disabledReason?: string;
  icon?: ReactNode;
  disabled?: boolean;
  mention: Mention;
}

/** The other names a tool is found by. */
const ALIASES: Record<string, string> = {
  // i18n-ignore
  image: "圖片生成 图片生成 畫圖 画图 生圖 生图 圖 图 畫 画 image draw picture",
  // i18n-ignore
  edit: "編輯圖片 编辑图片 改圖 改图 修圖 修图 edit picture image",
  // i18n-ignore
  search: "網路搜尋 网络搜索 搜尋 搜索 搜 查 search web google",
  // i18n-ignore
  fetch: "讀取網頁 读取网页 開網頁 网页 讀 读 read page fetch url",
  // i18n-ignore
  code: "執行程式 执行代码 程式 代码 算 code python run",
  // i18n-ignore
  speak: "唸出來 朗读 朗讀 語音 语音 唸 念 read aloud speak tts",
  // i18n-ignore
  transcribe: "轉成文字 转成文字 聽寫 听写 逐字稿 transcribe stt",
};
const ICONS = {
  image: ImageIcon,
  edit: Pencil,
  search: Globe,
  fetch: Download,
  code: Code2,
  speak: AudioLines,
  transcribe: Captions,
};
export type ToolRef = keyof typeof ICONS;

export interface Catalog {
  /** Each tool with why it cannot run now, "" when it can. A tool left out is not offered. */
  tools: Partial<Record<ToolRef, string>>;
  servers?: readonly {
    name: string;
    ok: boolean;
    tools: readonly string[];
  }[];
  agents?: readonly { id: string; label: string; installed: boolean }[];
  skills?: readonly { id: string; name: string; about?: string }[];
  notes?: readonly { id: string; title: string }[];
  files?: readonly { id: string; name: string }[];
  members?: readonly { id: string; name: string; role?: string }[];
}

const make = (
  kind: Mention["kind"],
  ref: string,
  label: string,
  group: string,
  icon: typeof Globe,
  { why = "", names = "", tool = "" } = {},
): MentionItem => {
  const id = `${kind}:${ref}${tool ? `:${tool}` : ""}`;
  return {
    id,
    label,
    group,
    keywords: names ? names.split(" ") : undefined,
    disabledReason: why || undefined,
    icon: createElement(icon, { size: 14 }),
    mention: { id, kind, ref, label, ...(tool ? { tool } : {}) },
  };
};

/** The groups of the list, in the order they stand, with their headings. */
export const mentionGroups = () =>
  [
    "member",
    "tool",
    "connector",
    "agent",
    "skill",
    "note",
    "file",
    // i18n-keys: playground.mention.group.
  ].map((id) => ({ id, label: tr(`playground.mention.group.${id}`) }));

export function mentionItems(c: Catalog): MentionItem[] {
  const group = (g: string) => g;
  return [
    ...(c.members ?? []).map((m) =>
      make("agent", m.id, m.name, group("member"), User, { names: m.role }),
    ),
    ...(Object.keys(ICONS) as ToolRef[])
      .filter((ref) => c.tools[ref] !== undefined)
      .map((ref) =>
        // i18n-keys: playground.mention.tool.
        make(
          "tool",
          ref,
          tr(`playground.mention.tool.${ref}`),
          group("tool"),
          ICONS[ref],
          { why: c.tools[ref], names: ALIASES[ref] },
        ),
      ),
    ...(c.servers ?? []).flatMap((s) => {
      const why = s.ok ? "" : t("playground.mention.why.offline");
      return [
        make("mcp", s.name, s.name, group("connector"), Plug, { why }),
        ...s.tools.map((tool) =>
          make(
            "mcp",
            s.name,
            `${s.name} · ${tool}`,
            group("connector"),
            Wrench,
            {
              why,
              tool,
            },
          ),
        ),
      ];
    }),
    ...(c.agents ?? []).map((a) =>
      make("agent", a.id, a.label, group("agent"), Bot, {
        why: a.installed ? "" : t("playground.mention.why.notInstalled"),
        names: `agent ${a.id}`,
      }),
    ),
    ...(c.skills ?? []).map((s) =>
      make("skill", s.id, s.name, group("skill"), BookMarked),
    ),
    ...(c.notes ?? []).map((n) =>
      make("note", n.id, n.title, group("note"), FileText),
    ),
    ...(c.files ?? []).map((f) =>
      make("file", f.id, f.name, group("file"), FileText),
    ),
  ];
}
