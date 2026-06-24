import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const serverDir = dirname(fileURLToPath(import.meta.url));
const githubMcpServerPath = join(serverDir, "github-mcp-server.ts");

function createChildEnvironment() {
  const env: Record<string, string> = {};

  for (const [key, value] of Object.entries(process.env)) {
    if (typeof value === "string") {
      env[key] = value;
    }
  }

  env.GITHUB_TOKEN = process.env.GITHUB_TOKEN?.trim() ?? "";

  return env;
}

async function main() {
  const transport = new StdioClientTransport({
    command: "tsx",
    args: [githubMcpServerPath],
    cwd: serverDir,
    env: createChildEnvironment()
  });
  const client = new Client({
    name: "day-7-github-mcp-check",
    version: "1.0.0"
  });

  try {
    await client.connect(transport);

    const tools = (await client.listTools()) as {
      tools: Array<{
        name: string;
      }>;
    };
    const tool = tools.tools.find((entry: { name: string }) => entry.name === "github_get_repo");

    if (!tool) {
      throw new Error("github_get_repo was not returned by listTools().");
    }

    const result: any = await client.callTool({
      name: "github_get_repo",
      arguments: {
        owner: "microsoft",
        repo: "typescript"
      }
    });

    if (result.isError) {
      const text = result.content.find((entry: { type: "text"; text: string }) => entry.type === "text");
      throw new Error(text?.type === "text" ? text.text : "github_get_repo returned an error.");
    }

    console.log(JSON.stringify(result.structuredContent ?? result, null, 2));
  } finally {
    await client.close();
  }
}

main().catch((error: unknown) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
