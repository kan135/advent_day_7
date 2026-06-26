import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { spawn, type ChildProcess } from "node:child_process";
import assert from "node:assert/strict";

const tsxBinary = join(process.cwd(), "node_modules", ".bin", "tsx");

function readJsonBody(request: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => chunks.push(chunk));
    request.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      resolve(raw ? JSON.parse(raw) : null);
    });
    request.on("error", reject);
  });
}

async function waitForHttp(url: string, attempts = 40) {
  for (let index = 0; index < attempts; index += 1) {
    try {
      const response = await fetch(url);
      if (response.ok) {
        return;
      }
    } catch {
      // retry
    }

    await new Promise((resolve) => setTimeout(resolve, 250));
  }

  throw new Error(`Timed out waiting for ${url}`);
}

async function createTempBackendState(tempDir: string, state: unknown) {
  await writeFile(join(tempDir, "github-commit-scheduler.json"), `${JSON.stringify(state, null, 2)}\n`, "utf8");
}

function spawnProcess(command: string, args: string[], env: NodeJS.ProcessEnv) {
  return spawn(command, args, {
    env,
    stdio: ["ignore", "pipe", "pipe"]
  });
}

function closeProcess(child: ChildProcess | null) {
  if (!child || child.killed) {
    return;
  }

  child.kill("SIGTERM");
}

async function main() {
  const tempDir = await mkdtemp(join(tmpdir(), "day7-github-mcp-"));
  const commits = Array.from({ length: 31 }, (_, index) => {
    const commitNumber = index + 1;
    const sha = String(commitNumber).padStart(40, String(commitNumber % 10));
    return {
      sha,
      html_url: `https://example.com/commit/${commitNumber}`,
      commit: {
        message:
          commitNumber === 1
            ? "Add scheduler summary export\n\nMore details"
            : commitNumber === 31
              ? "Initial backend sync"
              : `Commit ${commitNumber}`,
        author: {
          name: "Test User",
          date: `2026-06-26T${String(10 - Math.floor(commitNumber / 10)).padStart(2, "0")}:00:00Z`
        }
      },
      author: {
        login: "test-user"
      }
    };
  });
  const requestedPages: number[] = [];

  const mockGitHubServer = createServer(async (request: IncomingMessage, response: ServerResponse) => {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");

    if (request.method === "GET" && url.pathname === "/repos/kan135/advent_day_7") {
      response.writeHead(200, {
        "Content-Type": "application/json"
      });
      response.end(JSON.stringify({ default_branch: "main" }));
      return;
    }

    if (request.method === "GET" && url.pathname === "/repos/kan135/advent_day_7/commits") {
      requestedPages.push(Number(url.searchParams.get("page") ?? "1"));
      const page = Number(url.searchParams.get("page") ?? "1");
      if (page === 1) {
        response.writeHead(200, {
          "Content-Type": "application/json"
        });
        response.end(JSON.stringify(commits.slice(0, 30)));
        return;
      }

      if (page === 2) {
        response.writeHead(200, {
          "Content-Type": "application/json"
        });
        response.end(JSON.stringify(commits.slice(30)));
        return;
      }

      response.writeHead(200, {
        "Content-Type": "application/json"
      });
      response.end(JSON.stringify([]));
      return;
    }

    response.writeHead(404, {
      "Content-Type": "application/json"
    });
    response.end(JSON.stringify({ error: "not found" }));
  });

  const mockGitHubPort = await new Promise<number>((resolve) => {
    mockGitHubServer.listen(0, "127.0.0.1", () => {
      const address = mockGitHubServer.address();
      assert.ok(address && typeof address === "object");
      resolve(address.port);
    });
  });

  async function startBackend(tempRoot: string, extraEnv: Record<string, string> = {}) {
    const backendPort = await new Promise<number>((resolve) => {
      const server = createServer();
      server.listen(0, "127.0.0.1", () => {
        const address = server.address();
        assert.ok(address && typeof address === "object");
        const port = address.port;
        server.close(() => resolve(port));
      });
    });

    const backendProcess = spawnProcess(
      tsxBinary,
      ["server/index.ts"],
      {
        ...process.env,
        PORT: String(backendPort),
        SERVER_DATA_DIR: tempRoot,
        GITHUB_API_BASE_URL: `http://127.0.0.1:${mockGitHubPort}`,
        DEEPSEEK_API_KEY: process.env.DEEPSEEK_API_KEY || "",
        DEEPSEEK_MODEL: process.env.DEEPSEEK_MODEL || "deepseek-v4-flash",
        ...extraEnv
      }
    );

    backendProcess.stderr?.on("data", (chunk) => {
      process.stderr.write(chunk);
    });

    await waitForHttp(`http://127.0.0.1:${backendPort}/api/health`);
    return {
      backendPort,
      backendProcess
    };
  }

  async function connectMcpClient(backendPort: number) {
    const transport = new StdioClientTransport({
      command: tsxBinary,
      args: ["server/github-commit-mcp-server.ts"],
      env: {
        ...process.env,
        MCP_BACKEND_URL: `http://127.0.0.1:${backendPort}`
      }
    });
    const mcpClient = new Client({
      name: "github-commit-mcp-check",
      version: "1.0.0"
    });
    await mcpClient.connect(transport);
    return {
      mcpClient,
      transport
    };
  }

  let backendProcess: ChildProcess | null = null;
  let mcpClient: Client | null = null;
  let transport: StdioClientTransport | null = null;

  try {
    const backend = await startBackend(tempDir);
    backendProcess = backend.backendProcess;

    const connection = await connectMcpClient(backend.backendPort);
    mcpClient = connection.mcpClient;
    transport = connection.transport;

    const toolsResult = await mcpClient.listTools();
    const toolNames = toolsResult.tools.map((tool) => tool.name).sort();
    assert.deepEqual(toolNames, [
      "cancel_github_commit_summary",
      "get_commit_summary_report",
      "run_github_commit_summary_now",
      "schedule_github_commit_summary"
    ]);

    const scheduled = await mcpClient.callTool({
      name: "schedule_github_commit_summary",
      arguments: {
        userId: "mcpcheck_user",
        owner: "kan135",
        repo: "advent_day_7",
        intervalMinutes: 1,
        runImmediately: false
      }
    });
    assert.notEqual(scheduled.isError, true);
    const scheduledPayload = JSON.parse((scheduled as any).content[0].text) as {
      job: { id: string };
      immediateRun: unknown;
    };
    assert.ok(scheduledPayload.job.id);

    const runResult = await mcpClient.callTool({
      name: "run_github_commit_summary_now",
      arguments: {
        jobId: scheduledPayload.job.id
      }
    });
    assert.notEqual(runResult.isError, true);

    const reportResult = await mcpClient.callTool({
      name: "get_commit_summary_report",
      arguments: {
        jobId: scheduledPayload.job.id
      }
    });
    assert.notEqual(reportResult.isError, true);
    const reportPayload = JSON.parse((reportResult as any).content[0].text) as {
      job: { lastSeenSha: string | null };
      runs: Array<{ status: string; newCommitCount: number }>;
      summaries: Array<{ commitCount: number; text: string }>;
      latestSummary: { commitCount: number; text: string } | null;
      reportText: string;
    };

    assert.equal(reportPayload.runs[0]?.status, "success");
    assert.equal(reportPayload.runs[0]?.newCommitCount, commits.length);
    assert.equal(reportPayload.summaries[0]?.commitCount, commits.length);
    assert.ok(reportPayload.reportText.includes("Сводка новых коммитов"));
    assert.ok(reportPayload.latestSummary?.text.includes("Add scheduler summary export"));
    assert.ok(requestedPages.includes(2));

    const zeroCommitRunResult = await mcpClient.callTool({
      name: "run_github_commit_summary_now",
      arguments: {
        jobId: scheduledPayload.job.id
      }
    });
    assert.notEqual(zeroCommitRunResult.isError, true);
    const zeroCommitPayload = JSON.parse((zeroCommitRunResult as any).content[0].text) as {
      runs: Array<{ status: string; newCommitCount: number; summaryId: string | null }>;
      summaries: Array<{ commitCount: number; text: string }>;
      latestSummary: { commitCount: number; text: string } | null;
    };
    assert.equal(zeroCommitPayload.runs[0]?.status, "skipped");
    assert.equal(zeroCommitPayload.runs[0]?.newCommitCount, 0);
    assert.ok(zeroCommitPayload.runs[0]?.summaryId);
    assert.equal(zeroCommitPayload.summaries[0]?.commitCount, 0);
    assert.ok(zeroCommitPayload.latestSummary?.text.includes("Новых коммитов: 0"));

    const replacement = await mcpClient.callTool({
      name: "schedule_github_commit_summary",
      arguments: {
        userId: "mcpcheck_user",
        owner: "kan135",
        repo: "advent_day_7",
        intervalMinutes: 1,
        runImmediately: false
      }
    });
    assert.notEqual(replacement.isError, true);
    const replacementPayload = JSON.parse((replacement as any).content[0].text) as {
      job: { id: string };
    };
    assert.notEqual(replacementPayload.job.id, scheduledPayload.job.id);

    const oldJobReport = await mcpClient.callTool({
      name: "get_commit_summary_report",
      arguments: {
        jobId: scheduledPayload.job.id
      }
    });
    assert.equal(oldJobReport.isError, true);

    const ownerRepoReport = await mcpClient.callTool({
      name: "get_commit_summary_report",
      arguments: {
        owner: "kan135",
        repo: "advent_day_7"
      }
    });
    assert.notEqual(ownerRepoReport.isError, true);
    const ownerRepoPayload = JSON.parse((ownerRepoReport as any).content[0].text) as {
      job: { id: string };
    };
    assert.equal(ownerRepoPayload.job.id, replacementPayload.job.id);

    const cancelResult = await mcpClient.callTool({
      name: "cancel_github_commit_summary",
      arguments: {
        jobId: replacementPayload.job.id
      }
    });
    assert.notEqual(cancelResult.isError, true);

    const overflowStartPageRequestCount = requestedPages.length;
    const overflowTempDir = await mkdtemp(join(tmpdir(), "day7-github-overflow-"));
    const overflowJobId = "overflow_job";
    const overflowJobState = {
      version: 1,
      jobs: {
        [overflowJobId]: {
          id: overflowJobId,
          userId: "mcpcheck_user",
          owner: "kan135",
          repo: "advent_day_7",
          branch: "main",
          intervalMinutes: 1,
          runImmediately: false,
          lastSeenSha: commits[30].sha,
          nextRunAt: "2026-06-26T00:00:00.000Z",
          lastRunAt: null,
          createdAt: "2026-06-26T00:00:00.000Z",
          updatedAt: "2026-06-26T00:00:00.000Z"
        }
      },
      runs: {
        [overflowJobId]: []
      },
      summaries: {
        [overflowJobId]: []
      }
    };
    await createTempBackendState(overflowTempDir, overflowJobState);

    const overflowBackend = await startBackend(overflowTempDir, {
      GITHUB_COMMITS_MAX_PAGES: "1"
    });
    const overflowConnection = await connectMcpClient(overflowBackend.backendPort);
    const overflowMcpClient = overflowConnection.mcpClient;
    const overflowTransport = overflowConnection.transport;

    try {
      const overflowRunResult = await overflowMcpClient.callTool({
        name: "run_github_commit_summary_now",
        arguments: {
          jobId: overflowJobId
        }
      });
      assert.notEqual(overflowRunResult.isError, true);
      const overflowRunPayload = JSON.parse((overflowRunResult as any).content[0].text) as {
        runs: Array<{ status: string; error?: string | null; summaryId: string | null }>;
        job: { lastSeenSha: string | null };
      };
      assert.notEqual(overflowRunPayload.runs[0]?.status, "success");
      assert.ok(overflowRunPayload.runs[0]?.error?.includes("pagination cap"));
      assert.equal(overflowRunPayload.job.lastSeenSha, commits[30].sha);

      const overflowReportResult = await overflowMcpClient.callTool({
        name: "get_commit_summary_report",
        arguments: {
          jobId: overflowJobId
        }
      });
      assert.notEqual(overflowReportResult.isError, true);
      const overflowReportPayload = JSON.parse((overflowReportResult as any).content[0].text) as {
        runs: Array<{ status: string; error?: string | null }>;
        summaries: unknown[];
      };
      assert.notEqual(overflowReportPayload.runs[0]?.status, "success");
      assert.ok(overflowReportPayload.runs[0]?.error?.includes("pagination cap"));
      assert.equal(overflowReportPayload.summaries.length, 0);
      const overflowPageRequests = requestedPages.slice(overflowStartPageRequestCount);
      assert.deepEqual(overflowPageRequests, [1]);
    } finally {
      await overflowMcpClient.close().catch(() => undefined);
      await overflowTransport.close().catch(() => undefined);
      closeProcess(overflowBackend.backendProcess);
      await rm(overflowTempDir, { recursive: true, force: true });
    }

    console.log("mcp:check passed");
  } finally {
    if (mcpClient) {
      await mcpClient.close().catch(() => undefined);
    }
    if (transport) {
      await transport.close().catch(() => undefined);
    }
    closeProcess(backendProcess);
    await rm(tempDir, { recursive: true, force: true });
    mockGitHubServer.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
