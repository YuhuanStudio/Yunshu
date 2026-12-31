import { requestJsonAsCaller, type Connection } from "./api.ts";

// sent to the model, not shown: the title comes back in the conversation's own language
const ASK =
  "Name this conversation. Answer with the title only: at most 6 words, no quotes, no full stop, in the same language and script as the user's message.";

/** A model's answer as a one-line title, or "" when there is none to use. */
export function cleanTitle(text: string): string {
  const line =
    text
      .replace(/<think>[\s\S]*?(<\/think>|$)/g, "")
      .split("\n")
      .map((l) => l.trim())
      .find(Boolean) ?? "";
  const bare = line
    .replace(
      /^(#+\s*|\*+|title\s*[:：]\s*|标题\s*[:：]\s*|標題\s*[:：]\s*)/i,
      "",
    )
    .replace(/^["'“‘「『《*\s]+|["'”’」』》*\s.。!！]+$/g, "")
    .replace(/\s+/g, " ");
  const chars = [...bare];
  return chars.length > 60 ? `${chars.slice(0, 59).join("")}…` : bare;
}

/** Ask the model that answered for a short title. Any failure is "": the chat keeps the one it has. */
export async function askTitle(
  connection: Connection,
  model: string,
  question: string,
  reply: string,
  signal: AbortSignal,
): Promise<string> {
  try {
    const res = await requestJsonAsCaller<{
      choices?: { message?: { content?: string } }[];
    }>(connection, "/chat/completions", {
      method: "POST",
      body: {
        model,
        messages: [
          { role: "system", content: ASK },
          {
            role: "user",
            content: `${question.slice(0, 2000)}\n\n---\n\n${reply.slice(0, 800)}`,
          },
        ],
        temperature: 0.2,
        max_tokens: 40,
        enable_thinking: false,
        stream: false,
      },
      signal,
    });
    return cleanTitle(res.choices?.[0]?.message?.content ?? "");
  } catch {
    return "";
  }
}
