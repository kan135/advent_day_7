import assert from "node:assert/strict";
import { readFile, rm } from "node:fs/promises";
import { getOrchestrationResultFilePath, listOrchestrationTools, runResearchReport } from "./mcp-orchestration.js";

function assertRouteEntryShape(entry: {
  id: unknown;
  order: unknown;
  phase: unknown;
  server: unknown;
  toolName: unknown;
  reason: unknown;
  status: unknown;
  durationMs: unknown;
  inputSummary: unknown;
  outputSummary: unknown;
  isError: unknown;
  preview: unknown;
}) {
  const routeEntry = entry as Record<string, unknown>;
  assert.equal(typeof routeEntry.id, "string");
  assert.ok((routeEntry.id as string).length > 0);
  assert.equal(typeof routeEntry.order, "number");
  assert.ok(Number.isInteger(routeEntry.order as number));
  assert.ok(routeEntry.phase === "discover" || routeEntry.phase === "decide" || routeEntry.phase === "call");
  assert.ok(
    routeEntry.server === "news-server" ||
      routeEntry.server === "analysis-server" ||
      routeEntry.server === "files-server"
  );
  assert.ok(
    routeEntry.toolName === "listTools" ||
      routeEntry.toolName === "search" ||
      routeEntry.toolName === "rankArticles" ||
      routeEntry.toolName === "summarize" ||
      routeEntry.toolName === "saveToFile"
  );
  assert.equal(typeof routeEntry.reason, "string");
  assert.ok((routeEntry.reason as string).length > 0);
  assert.ok(routeEntry.status === "done" || routeEntry.status === "error");
  assert.equal(typeof routeEntry.durationMs, "number");
  assert.ok(Number.isFinite(routeEntry.durationMs as number));
  assert.equal(typeof routeEntry.inputSummary, "string");
  assert.equal(typeof routeEntry.outputSummary, "string");
  assert.equal(typeof routeEntry.isError, "boolean");
  assert.equal(typeof routeEntry.preview, "string");
}

function assertServerTools(server: {
  name: unknown;
  transport: unknown;
  entrypoint: unknown;
  tools: Array<{ name?: unknown }>;
}) {
  assert.ok(
    server.name === "news-server" ||
      server.name === "analysis-server" ||
      server.name === "files-server"
  );
  assert.equal(server.transport, "stdio");
  assert.equal(typeof server.entrypoint, "string");
  assert.ok((server.entrypoint as string).length > 0);
}

function assertDeepSeekDialog(entry: {
  deepSeekDialog?: unknown;
}) {
  assert.ok(entry.deepSeekDialog && typeof entry.deepSeekDialog === "object");

  const dialog = entry.deepSeekDialog as {
    attempts?: Array<{
      attempt?: unknown;
      request?: {
        model?: unknown;
        messages?: Array<{
          role?: unknown;
          content?: unknown;
        }>;
      };
      response?: {
        attempt?: unknown;
        rawContent?: unknown;
        parsedJson?: unknown;
        parsedDecision?: unknown;
      };
      validation?: {
        accepted?: unknown;
        reason?: unknown;
        error?: unknown;
        selectedTarget?: unknown;
      };
    }>;
  };

  assert.ok(Array.isArray(dialog.attempts));
  assert.ok(dialog.attempts.length > 0);

  const serializedDialog = JSON.stringify(dialog);
  const apiKey = process.env.DEEPSEEK_API_KEY?.trim();
  assert.ok(apiKey);
  assert.ok(!serializedDialog.includes(apiKey));

  dialog.attempts.forEach((attempt) => {
    assert.equal(typeof attempt.attempt, "number");
    assert.ok(attempt.request && typeof attempt.request === "object");
    assert.equal(typeof attempt.request.model, "string");
    assert.ok(Array.isArray(attempt.request.messages));
    assert.ok(attempt.request.messages.length > 0);
    assert.ok(attempt.request.messages.every((message) => message && typeof message === "object"));
    assert.ok(attempt.response && typeof attempt.response === "object");
    assert.equal(typeof attempt.response.attempt, "number");
    assert.equal(typeof attempt.response.rawContent, "string");
    assert.ok((attempt.response.rawContent as string).length > 0);
    assert.ok(attempt.validation && typeof attempt.validation === "object");
  });

  assert.ok(dialog.attempts.some((attempt) => attempt.validation?.accepted === true));
  assert.equal(dialog.attempts.at(-1)?.validation?.accepted, true);
}

async function main() {
  const toolsResult = await listOrchestrationTools();
  assert.equal(toolsResult.servers.length >= 3, true);

  const serverTools = new Map(
    toolsResult.servers.map((server) => [server.name, server.tools.map((tool) => tool.name).sort()])
  );

  assert.deepEqual(serverTools.get("news-server"), ["search"]);
  assert.deepEqual(serverTools.get("analysis-server"), ["rankArticles", "summarize"]);
  assert.deepEqual(serverTools.get("files-server"), ["saveToFile"]);
  toolsResult.servers.forEach(assertServerTools);
  toolsResult.routeTimeline.forEach(assertRouteEntryShape);
  assert.ok(toolsResult.routeTimeline.every((entry) => entry.status === "done"));
  assert.ok(toolsResult.routeTimeline.every((entry) => entry.isError === false));
  assert.deepEqual(
    toolsResult.routeTimeline.map((entry) => `${entry.phase}:${entry.server}:${entry.toolName}`),
    [
      "discover:news-server:listTools",
      "discover:analysis-server:listTools",
      "discover:files-server:listTools"
    ]
  );

  console.log(
    `Orchestration servers: ${toolsResult.servers.map((server) => server.name).join(", ")}`
  );

  assert.ok(process.env.GNEWS_API_KEY?.trim(), "GNEWS_API_KEY is required for orchestration:check.");
  assert.ok(process.env.DEEPSEEK_API_KEY?.trim(), "DEEPSEEK_API_KEY is required for orchestration:check.");

  const query = "OpenAI";
  const result = await runResearchReport(query, "ru", 3);
  assert.equal(result.ok, true);
  assert.ok(result.summary);
  assert.ok(result.fileName);
  assert.ok(result.fileUrl);
  assert.ok(result.articles.length > 0);
  assert.ok(result.rankedArticles.length > 0);
  assert.equal(result.servers.length, 3);
  result.routeTimeline.forEach(assertRouteEntryShape);
  assert.ok(result.routeTimeline.every((entry) => entry.status === "done"));
  assert.ok(result.routeTimeline.every((entry) => entry.isError === false));
  assert.ok(result.routeTimeline.some((entry) => entry.phase === "discover" && entry.status === "done"));

  const decisionEntries = result.routeTimeline.filter((entry) => entry.phase === "decide");
  assert.equal(decisionEntries.length, 4);
  assert.ok(decisionEntries.every((entry) => entry.reason.includes("DeepSeek выбрал")));
  assert.ok(decisionEntries.every((entry) => entry.outputSummary.includes("DeepSeek выбрал")));
  decisionEntries.forEach(assertDeepSeekDialog);

  const callSignature = result.routeTimeline
    .filter((entry) => entry.phase === "call")
    .map((entry) => `${entry.server}:${entry.toolName}:${entry.status}`);
  assert.deepEqual(callSignature, [
    "news-server:search:done",
    "analysis-server:rankArticles:done",
    "analysis-server:summarize:done",
    "files-server:saveToFile:done"
  ]);

  assert.deepEqual(
    result.routeTimeline.map((entry) => `${entry.phase}:${entry.server}:${entry.toolName}`),
    [
      "discover:news-server:listTools",
      "discover:analysis-server:listTools",
      "discover:files-server:listTools",
      "decide:news-server:search",
      "call:news-server:search",
      "decide:analysis-server:rankArticles",
      "call:analysis-server:rankArticles",
      "decide:analysis-server:summarize",
      "call:analysis-server:summarize",
      "decide:files-server:saveToFile",
      "call:files-server:saveToFile"
    ]
  );

  const savedPath = getOrchestrationResultFilePath(result.fileName);
  assert.ok(savedPath);
  const savedText = await readFile(savedPath, "utf8");
  assert.ok(savedText.includes(result.summary.slice(0, 20)));
  await rm(savedPath);
  console.log(`Orchestration smoke check passed for ${query}.`);
}

try {
  await main();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
