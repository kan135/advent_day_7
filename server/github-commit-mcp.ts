import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import * as z from "zod";

type BackendJsonResponse<T> = T & {
  error?: string;
};

const backendBaseUrl = process.env.MCP_BACKEND_URL?.trim() || "http://localhost:3001";

async function callBackendJson<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch(`${backendBaseUrl.replace(/\/$/, "")}${path}`, init);
  const rawBody = await response.text();
  let payload: unknown = null;

  if (rawBody.trim()) {
    try {
      payload = JSON.parse(rawBody) as unknown;
    } catch {
      payload = rawBody;
    }
  }

  if (!response.ok) {
    const message =
      payload && typeof payload === "object" && "error" in payload && typeof payload.error === "string"
        ? payload.error
        : `Backend request failed with ${response.status}`;
    throw new Error(message);
  }

  return payload as T;
}

function toJsonText(value: unknown) {
  return `${JSON.stringify(value, null, 2)}\n`;
}

function createToolResult(value: unknown) {
  return {
    content: [
      {
        type: "text" as const,
        text: toJsonText(value)
      }
    ]
  };
}

export function createGithubCommitMcpServer() {
  const server = new McpServer({
    name: "github-commit-scheduler",
    version: "1.0.0"
  });
  const registerTool = server.registerTool.bind(server) as any;

  registerTool(
    "schedule_github_commit_summary",
    {
      description: "Schedule periodic GitHub commit summaries in the backend scheduler.",
      inputSchema: {
        userId: z.string().trim().min(1).optional(),
        owner: z.string().trim().min(1).optional(),
        repo: z.string().trim().min(1).optional(),
        branch: z.string().trim().min(1).optional(),
        intervalMinutes: z.number().int().positive().default(1).optional(),
        runImmediately: z.boolean().default(true).optional()
      }
    },
    async (args: Record<string, unknown>) => {
      const result = await callBackendJson<BackendJsonResponse<{
        job: unknown;
        immediateRun: unknown;
      }>>("/api/github-commits/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(args)
      });

      return createToolResult(result);
    }
  );

  registerTool(
    "run_github_commit_summary_now",
    {
      description: "Run an existing GitHub commit summary job immediately.",
      inputSchema: {
        jobId: z.string().trim().min(1)
      }
    },
    async ({ jobId }: { jobId: string }) => {
      const result = await callBackendJson<BackendJsonResponse<unknown>>(
        `/api/github-commits/jobs/${encodeURIComponent(jobId)}/run`,
        {
          method: "POST"
        }
      );

      return createToolResult(result);
    }
  );

  registerTool(
    "get_commit_summary_report",
    {
      description: "Fetch an aggregated report for a commit summary job.",
      inputSchema: {
        jobId: z.string().trim().min(1).optional(),
        owner: z.string().trim().min(1).optional(),
        repo: z.string().trim().min(1).optional()
      }
    },
    async (args: Record<string, unknown>) => {
      const query = new URLSearchParams();
      if (typeof args.jobId === "string" && args.jobId) {
        query.set("jobId", args.jobId);
      }
      if (typeof args.owner === "string" && args.owner) {
        query.set("owner", args.owner);
      }
      if (typeof args.repo === "string" && args.repo) {
        query.set("repo", args.repo);
      }

      const result = await callBackendJson<BackendJsonResponse<unknown>>(
        `/api/github-commits/report?${query.toString()}`,
        {}
      );

      return createToolResult(result);
    }
  );

  registerTool(
    "cancel_github_commit_summary",
    {
      description: "Cancel a scheduled GitHub commit summary job.",
      inputSchema: {
        jobId: z.string().trim().min(1)
      }
    },
    async ({ jobId }: { jobId: string }) => {
      const result = await callBackendJson<BackendJsonResponse<unknown>>(
        `/api/github-commits/jobs/${encodeURIComponent(jobId)}`,
        {
          method: "DELETE"
        }
      );

      return createToolResult(result);
    }
  );

  return server;
}

export async function runGithubCommitMcpServer() {
  const server = createGithubCommitMcpServer();
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

export async function connectGithubCommitMcpClient(transport: StdioClientTransport) {
  const client = new Client({
    name: "github-commit-scheduler-check",
    version: "1.0.0"
  });

  await client.connect(transport);
  return client;
}
