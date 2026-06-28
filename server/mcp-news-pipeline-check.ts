import assert from "node:assert/strict";
import { readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import {
  listNewsPipelineTools,
  newsPipelineResultsDir,
  runNewsPipeline
} from "./mcp-news-pipeline.js";

function assertTraceEntryShape(entry: {
  id: unknown;
  operation: unknown;
  toolName: unknown;
  server: unknown;
  transport: unknown;
  status: unknown;
  durationMs: unknown;
  inputSummary: unknown;
  outputSummary: unknown;
  isError: unknown;
  preview: unknown;
}) {
  const traceEntry = entry as Record<string, unknown>;
  assert.equal(typeof traceEntry.id, "string");
  assert.ok((traceEntry.id as string).length > 0);
  assert.ok(traceEntry.operation === "listTools" || traceEntry.operation === "callTool");
  assert.ok(
    traceEntry.toolName === "search" ||
      traceEntry.toolName === "summarize" ||
      traceEntry.toolName === "saveToFile" ||
      traceEntry.toolName === null
  );
  assert.equal(traceEntry.server, "news-pipeline");
  assert.equal(traceEntry.transport, "stdio");
  assert.ok(traceEntry.status === "done" || traceEntry.status === "error");
  assert.equal(typeof traceEntry.durationMs, "number");
  assert.ok(Number.isFinite(traceEntry.durationMs as number));
  assert.equal(typeof traceEntry.inputSummary, "string");
  assert.equal(typeof traceEntry.outputSummary, "string");
  assert.equal(typeof traceEntry.isError, "boolean");
  assert.equal(typeof traceEntry.preview, "string");
}

async function main() {
  const toolsResult = await listNewsPipelineTools();
  const toolNames = toolsResult.tools.map((tool) => tool.name).sort();
  const toolsTrace = toolsResult.mcpTrace;
  assert.equal(toolsTrace.length, 1);
  assertTraceEntryShape(toolsTrace[0]);
  assert.equal(toolsTrace[0].operation, "listTools");
  assert.equal(toolsTrace[0].toolName, null);
  assert.equal(toolsTrace[0].status, "done");
  assert.equal(toolsTrace[0].isError, false);
  assert.deepEqual(toolNames, ["saveToFile", "search", "summarize"]);
  console.log(`MCP tools: ${toolNames.join(", ") || "none"}`);
  console.log(`MCP trace: ${toolsTrace[0].operation} ${toolsTrace[0].status}`);

  if (!process.env.GNEWS_API_KEY?.trim() || !process.env.DEEPSEEK_API_KEY?.trim()) {
    console.log("Skipping full pipeline: GNEWS_API_KEY or DEEPSEEK_API_KEY is missing.");
    return;
  }

  const query = "OpenAI";
  const result = await runNewsPipeline(query, "ru", 3);
  assert.equal(result.ok, true);
  assert.ok(result.summary);
  assert.ok(result.fileName);
  assert.ok(result.fileUrl);
  assert.ok(result.articles.length > 0);
  assert.equal(result.mcpTrace.length, 3);
  const traceSignature = result.mcpTrace.map((entry) => `${entry.operation}:${entry.toolName ?? "null"}`);
  assert.deepEqual(traceSignature, [
    "callTool:search",
    "callTool:summarize",
    "callTool:saveToFile"
  ]);
  result.mcpTrace.forEach(assertTraceEntryShape);

  const savedText = await readFile(join(newsPipelineResultsDir, result.fileName), "utf8");
  assert.ok(savedText.includes(result.summary.slice(0, 20)));

  await rm(join(newsPipelineResultsDir, result.fileName));
  console.log(`Pipeline smoke check passed for ${query}.`);
}

try {
  await main();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
}
