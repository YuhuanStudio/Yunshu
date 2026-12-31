/** The services with a remote MCP server of their own: the engine connects to it and keeps the sign-in. */
export const CONNECTORS = [
  ["notion", "Notion", "https://mcp.notion.com/mcp", "mcp.notion.com"],
  [
    "github",
    "GitHub",
    "https://api.githubcopilot.com/mcp/",
    "githubcopilot.com/mcp",
  ],
  ["linear", "Linear", "https://mcp.linear.app/mcp", "mcp.linear.app"],
  [
    "atlassian",
    "Atlassian",
    "https://mcp.atlassian.com/v2/mcp",
    "mcp.atlassian.com",
  ],
  ["canva", "Canva", "https://mcp.canva.com/mcp", "mcp.canva.com"],
  ["supabase", "Supabase", "https://mcp.supabase.com/mcp", "mcp.supabase.com"],
  ["sentry", "Sentry", "https://mcp.sentry.dev/mcp", "mcp.sentry.dev"],
  [
    "cloudflare",
    "Cloudflare",
    "https://mcp.cloudflare.com/mcp",
    "mcp.cloudflare.com",
  ],
  [
    "huggingface",
    "Hugging Face",
    "https://huggingface.co/mcp?login",
    "huggingface.co/mcp",
  ],
] as const;
