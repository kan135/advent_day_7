import "dotenv/config";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { mkdir, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createDeepSeekClient } from "./deepseek-client.js";
import { newsPipelineResultsDir } from "./mcp-news-pipeline.js";
import { z } from "zod";

type NewsSource = {
  name: string;
  url: string | null;
};

type NewsArticle = {
  title: string;
  description: string | null;
  content: string | null;
  url: string;
  image: string | null;
  publishedAt: string;
  source: NewsSource;
};

type SearchToolResult = {
  query: string;
  lang: NewsLanguage;
  max: number;
  articles: NewsArticle[];
};

type RankArticlesToolResult = {
  query: string;
  rankedArticles: RankedArticle[];
};

type SaveToFileToolResult = {
  fileName: string;
  fileUrl: string;
  bytes: number;
};

type ToolResult = {
  content: Array<{
    type: "text";
    text: string;
  }>;
  isError?: true;
};

type NewsLanguage = "ru" | "en";
type OrchestrationServerName = "news-server" | "analysis-server" | "files-server";
type OrchestrationPhase = "discover" | "decide" | "call";
type OrchestrationToolName = "listTools" | "search" | "rankArticles" | "summarize" | "saveToFile";
type OrchestrationDecisionToolName = Exclude<OrchestrationToolName, "listTools">;

export type OrchestrationRouteEntry = {
  id: string;
  order: number;
  phase: OrchestrationPhase;
  server: OrchestrationServerName;
  toolName: OrchestrationToolName;
  reason: string;
  status: "done" | "error";
  durationMs: number;
  inputSummary: string;
  outputSummary: string;
  isError: boolean;
  preview: string;
  deepSeekDialog?: DeepSeekDecisionDialog;
};

type DeepSeekDecisionRequest = {
  model: string;
  messages: Array<{
    role: "system" | "user";
    content: string;
  }>;
  response_format: {
    type: "json_object";
  };
  stream: false;
  temperature: 0;
  thinking: {
    type: "disabled";
  };
};

type DeepSeekDecisionResponse = {
  attempt: number;
  rawContent: string;
  parsedJson: unknown | null;
  parsedDecision: OrchestrationDecision | null;
  error?: string;
};

type DeepSeekDecisionValidation = {
  accepted: boolean;
  reason?: string;
  error?: string;
  selectedTarget?: OrchestrationDecisionTarget;
};

type DeepSeekDecisionAttempt = {
  attempt: number;
  request: DeepSeekDecisionRequest;
  response: DeepSeekDecisionResponse;
  validation: DeepSeekDecisionValidation;
};

type DeepSeekDecisionDialog = {
  attempts: DeepSeekDecisionAttempt[];
};

type RegisteredOrchestrationTool = {
  name: OrchestrationToolName;
  description: string;
};

type OrchestrationServerRegistration = {
  name: OrchestrationServerName;
  entrypoint: string;
  tools: RegisteredOrchestrationTool[];
};

type DiscoveryValidationResult =
  | {
      ok: true;
      servers: OrchestrationServerSummary[];
    }
  | {
      ok: false;
      error: string;
      failedServer: OrchestrationServerName;
      servers: OrchestrationServerSummary[];
    };

export type OrchestrationServerSummary = {
  name: OrchestrationServerName;
  transport: "stdio";
  entrypoint: string;
  tools: Array<{
    name: OrchestrationToolName;
    description?: string;
  }>;
};

export type OrchestrationStage = {
  name: "discover" | "search" | "rankArticles" | "summarize" | "saveToFile";
  status: "pending" | "running" | "done" | "error";
  detail?: string;
};

export type RankedArticle = NewsArticle & {
  score: number;
  matchedTerms: string[];
  position: number;
  reason: string;
};

type SummarizeArticleInput = NewsArticle & {
  score?: number;
  matchedTerms?: string[];
  position?: number;
  reason?: string;
};

type OrchestrationDecision = {
  server: OrchestrationServerName;
  toolName: OrchestrationDecisionToolName;
  reason: string;
};

type OrchestrationDecisionTarget = {
  server: OrchestrationServerName;
  toolName: OrchestrationDecisionToolName;
};

type OrchestrationFlowState = {
  articles: NewsArticle[];
  rankedArticles: RankedArticle[];
  summary: string | null;
  fileName: string | null;
  completedTools: string[];
};

export type OrchestrationToolsResponse = {
  servers: OrchestrationServerSummary[];
  routeTimeline: OrchestrationRouteEntry[];
};

export type ResearchReportResponse = {
  ok: boolean;
  query: string;
  lang: NewsLanguage;
  max: number;
  stages: OrchestrationStage[];
  servers: OrchestrationServerSummary[];
  routeTimeline: OrchestrationRouteEntry[];
  articles: NewsArticle[];
  rankedArticles: RankedArticle[];
  summary: string | null;
  fileName: string | null;
  fileUrl: string | null;
  error?: string;
};

const serverDir = dirname(fileURLToPath(import.meta.url));
const repoRootDir = dirname(serverDir);
const tsxBinary = process.platform === "win32"
  ? join(repoRootDir, "node_modules", ".bin", "tsx.cmd")
  : join(repoRootDir, "node_modules", ".bin", "tsx");
const resultsDir = newsPipelineResultsDir;
const gnewsApiKey = process.env.GNEWS_API_KEY?.trim() || null;
const deepseekApiKey = process.env.DEEPSEEK_API_KEY?.trim() || null;
const deepseekModel = process.env.DEEPSEEK_MODEL?.trim() || "deepseek-v4-flash";
const defaultNewsLanguage = normalizeNewsLanguage(process.env.GNEWS_DEFAULT_LANG) ?? "ru";
const MAX_NEWS_RESULTS = 20;
const DEEPSEEK_DECISION_ATTEMPTS = 2;

const newsLanguageSchema = z.enum(["ru", "en"]);
const searchInputSchema = z.object({
  query: z.string().trim().min(1, "query is required"),
  lang: newsLanguageSchema.default(defaultNewsLanguage),
  max: z.number().int().min(1).max(MAX_NEWS_RESULTS).default(10)
});
const rankArticlesInputSchema = z.object({
  query: z.string().trim().min(1, "query is required"),
  articles: z.array(
    z.object({
      title: z.string(),
      description: z.string().nullable(),
      content: z.string().nullable(),
      url: z.string().url(),
      image: z.string().nullable(),
      publishedAt: z.string(),
      source: z.object({
        name: z.string(),
        url: z.string().nullable()
      })
    })
  ).min(1, "articles are required")
});
const summarizeInputSchema = z.object({
  query: z.string().trim().min(1, "query is required"),
  articles: z.array(
    z.object({
      title: z.string(),
      description: z.string().nullable(),
      content: z.string().nullable(),
      url: z.string().url(),
      image: z.string().nullable(),
      publishedAt: z.string(),
      source: z.object({
        name: z.string(),
        url: z.string().nullable()
      }),
      score: z.number().optional(),
      matchedTerms: z.array(z.string()).optional(),
      position: z.number().optional(),
      reason: z.string().optional()
    })
  ).min(1, "articles are required"),
  lang: newsLanguageSchema.default(defaultNewsLanguage)
});
const saveToFileInputSchema = z.object({
  markdown: z.string().min(1, "markdown is required"),
  fileName: z.string().trim().min(1).optional()
});

const orchestrationRegistry: OrchestrationServerRegistration[] = [
  {
    name: "news-server",
    entrypoint: join(serverDir, "mcp-news-server.ts"),
    tools: [
      {
        name: "search",
        description: "Search recent news with GNews and return normalized article fields."
      }
    ]
  },
  {
    name: "analysis-server",
    entrypoint: join(serverDir, "mcp-analysis-server.ts"),
    tools: [
      {
        name: "rankArticles",
        description: "Rank articles deterministically by query relevance and recency."
      },
      {
        name: "summarize",
        description: "Summarize ranked articles into Markdown using DeepSeek."
      }
    ]
  },
  {
    name: "files-server",
    entrypoint: join(serverDir, "mcp-files-server.ts"),
    tools: [
      {
        name: "saveToFile",
        description: "Save Markdown into server/data/mcp-results with a safe .md filename."
      }
    ]
  }
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function normalizeNewsLanguage(value: unknown): NewsLanguage | null {
  return value === "ru" || value === "en" ? value : null;
}

function toolError(message: string): ToolResult {
  return {
    content: [
      {
        type: "text",
        text: message
      }
    ],
    isError: true
  };
}

function jsonToolResult(value: unknown): ToolResult {
  return {
    content: [
      {
        type: "text",
        text: `${JSON.stringify(value, null, 2)}\n`
      }
    ]
  };
}

function textToolResult(value: string): ToolResult {
  return {
    content: [
      {
        type: "text",
        text: value
      }
    ]
  };
}

function normalizeTraceText(value: string, maxLength = 180) {
  const compact = value.replace(/\s+/g, " ").trim();

  if (compact.length <= maxLength) {
    return compact;
  }

  return `${compact.slice(0, maxLength - 1)}…`;
}

function createId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function createTraceEntry(params: {
  phase: OrchestrationPhase;
  server: OrchestrationServerName;
  toolName: OrchestrationToolName;
  reason: string;
  status: "done" | "error";
  durationMs: number;
  inputSummary: string;
  outputSummary: string;
  isError: boolean;
  preview: string;
  order: number;
  deepSeekDialog?: DeepSeekDecisionDialog;
}): OrchestrationRouteEntry {
  const entry: OrchestrationRouteEntry = {
    id: createId(),
    order: params.order,
    phase: params.phase,
    server: params.server,
    toolName: params.toolName,
    reason: normalizeTraceText(params.reason, 220),
    status: params.status,
    durationMs: Math.max(0, Math.round(params.durationMs)),
    inputSummary: normalizeTraceText(params.inputSummary, 220),
    outputSummary: normalizeTraceText(params.outputSummary, 220),
    isError: params.isError,
    preview: normalizeTraceText(params.preview, 220)
  };

  if (params.deepSeekDialog && params.phase === "decide") {
    entry.deepSeekDialog = params.deepSeekDialog;
  }

  return entry;
}

function getTextContent(result: { content?: unknown }) {
  const content = Array.isArray(result.content)
    ? (result.content as Array<{ type?: string; text?: string }>)
    : [];
  const text = content.find((item) => item.type === "text")?.text;
  return typeof text === "string" ? text : "";
}

function parseJsonText(rawText: string) {
  try {
    return {
      value: JSON.parse(rawText) as unknown,
      error: null as string | null
    };
  } catch {
    return {
      value: null as unknown,
      error: "Инструмент вернул некорректный JSON."
    };
  }
}

function getProviderErrorMessage(status: number, payload: unknown) {
  if (isRecord(payload)) {
    const candidates = [payload.error, payload.message, payload.errors, payload.detail, payload.title];

    for (const candidate of candidates) {
      if (typeof candidate === "string" && candidate.trim()) {
        return candidate.trim();
      }
    }
  }

  return `Provider request failed with status ${status}.`;
}

function createSafeMarkdownFileName(input: string) {
  const normalized = input.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  const baseName = normalized
    .replace(/[^a-zA-Z0-9]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64) || "research-report";
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  const suffix = Math.random().toString(36).slice(2, 8);
  return `${baseName}-${timestamp}-${suffix}.md`;
}

function resolveResultFilePath(fileName: string) {
  if (basename(fileName) !== fileName || !fileName.endsWith(".md")) {
    return null;
  }

  const filePath = resolve(resultsDir, fileName);
  const normalizedResultsDir = `${resolve(resultsDir)}${process.platform === "win32" ? "\\" : "/"}`;

  if (!filePath.startsWith(normalizedResultsDir)) {
    return null;
  }

  return filePath;
}

function buildFileUrl(fileName: string) {
  return `/api/mcp/results/${encodeURIComponent(fileName)}`;
}

function buildSearchUrl(query: string, lang: NewsLanguage, max: number) {
  const url = new URL("https://gnews.io/api/v4/search");
  url.searchParams.set("q", query);
  url.searchParams.set("lang", lang);
  url.searchParams.set("max", String(max));
  url.searchParams.set("apikey", gnewsApiKey ?? "");
  url.searchParams.set("expand", "content");
  return url;
}

function normalizeArticle(value: unknown): NewsArticle | null {
  if (!isRecord(value)) {
    return null;
  }

  const source = isRecord(value.source) ? value.source : null;

  if (
    typeof value.title !== "string" ||
    typeof value.url !== "string" ||
    typeof value.publishedAt !== "string" ||
    !source ||
    typeof source.name !== "string"
  ) {
    return null;
  }

  return {
    title: value.title,
    description: typeof value.description === "string" ? value.description : null,
    content: typeof value.content === "string" ? value.content : null,
    url: value.url,
    image: typeof value.image === "string" ? value.image : null,
    publishedAt: value.publishedAt,
    source: {
      name: source.name,
      url: typeof source.url === "string" ? source.url : null
    }
  };
}

function getTextTokens(value: string) {
  return value
    .toLowerCase()
    .split(/[^a-z0-9\u0400-\u04ff]+/iu)
    .map((token) => token.trim())
    .filter((token) => token.length > 2);
}

function countTermHits(text: string, terms: string[]) {
  const lowered = text.toLowerCase();
  return terms.reduce((count, term) => count + (lowered.includes(term) ? 1 : 0), 0);
}

function scoreArticle(article: NewsArticle, queryTerms: string[], recencyBounds: { min: number; max: number }, position: number) {
  const title = article.title.toLowerCase();
  const description = article.description?.toLowerCase() ?? "";
  const content = article.content?.toLowerCase() ?? "";
  const articleText = `${title} ${description} ${content}`;
  const matchedTerms = queryTerms.filter((term) => articleText.includes(term));
  const titleHits = countTermHits(title, queryTerms);
  const descriptionHits = countTermHits(description, queryTerms);
  const contentHits = countTermHits(content, queryTerms);
  const publishedAtValue = Date.parse(article.publishedAt);
  const hasPublishedAt = Number.isFinite(publishedAtValue);
  const recencyRange = recencyBounds.max - recencyBounds.min;
  const recencyScore =
    hasPublishedAt && recencyRange > 0
      ? ((publishedAtValue - recencyBounds.min) / recencyRange) * 6
      : hasPublishedAt
        ? 3
        : 0;
  const positionScore = Math.max(0, 2.5 - position * 0.35);
  const queryCoverage = queryTerms.length > 0 ? (matchedTerms.length / queryTerms.length) * 8 : 0;
  const score = queryCoverage + titleHits * 5 + descriptionHits * 2 + contentHits + recencyScore + positionScore;

  return {
    score: Number(score.toFixed(3)),
    matchedTerms
  };
}

function getArticleRecencyBounds(articles: NewsArticle[]) {
  const timestamps = articles
    .map((article) => Date.parse(article.publishedAt))
    .filter((timestamp) => Number.isFinite(timestamp));

  if (timestamps.length === 0) {
    return {
      min: 0,
      max: 0
    };
  }

  return {
    min: Math.min(...timestamps),
    max: Math.max(...timestamps)
  };
}

function formatRouteToolLabel(toolName: OrchestrationToolName) {
  if (toolName === "listTools") {
    return "список инструментов";
  }

  if (toolName === "search") {
    return "поиск";
  }

  if (toolName === "rankArticles") {
    return "ранжирование";
  }

  if (toolName === "summarize") {
    return "сводка";
  }

  return "сохранение";
}

function summarizeListToolsOutput(result: { tools: Array<{ name: string }> }) {
  const toolNames = result.tools
    .map((tool) => tool.name)
    .filter((toolName): toolName is OrchestrationToolName =>
      toolName === "listTools" ||
      toolName === "search" ||
      toolName === "rankArticles" ||
      toolName === "summarize" ||
      toolName === "saveToFile"
    );

  return {
    outputSummary: `Найдено инструментов: ${toolNames.length}`,
    preview: toolNames.length > 0
      ? toolNames.map(formatRouteToolLabel).join(", ")
      : "Сервер не вернул инструменты."
  };
}

function summarizeCallToolInput(name: OrchestrationToolName, args: Record<string, unknown>) {
  if (name === "search") {
    const query = typeof args.query === "string" ? normalizeTraceText(args.query, 80) : "n/a";
    const lang = args.lang === "ru" || args.lang === "en" ? args.lang : "n/a";
    const max = typeof args.max === "number" ? args.max : "n/a";
    return `запрос="${query}" · язык=${lang} · максимум=${max}`;
  }

  if (name === "rankArticles") {
    const query = typeof args.query === "string" ? normalizeTraceText(args.query, 80) : "n/a";
    const articleCount = Array.isArray(args.articles) ? args.articles.length : "n/a";
    return `запрос="${query}" · статей=${articleCount}`;
  }

  if (name === "summarize") {
    const query = typeof args.query === "string" ? normalizeTraceText(args.query, 80) : "n/a";
    const lang = args.lang === "ru" || args.lang === "en" ? args.lang : "n/a";
    const articleCount = Array.isArray(args.articles) ? args.articles.length : "n/a";
    return `запрос="${query}" · статей=${articleCount} · язык=${lang}`;
  }

  const markdown = typeof args.markdown === "string" ? args.markdown.length : "n/a";
  const fileName = typeof args.fileName === "string" ? normalizeTraceText(args.fileName, 80) : "авто";
  return `markdown=${markdown} симв. · файл=${fileName}`;
}

function summarizeCallToolOutput(name: OrchestrationToolName, result: ToolResult) {
  if (result.isError) {
    const message = getTextContent(result);
    const preview = message ? normalizeTraceText(message) : "Инструмент вернул ошибку.";
    return {
      outputSummary: preview,
      preview
    };
  }

  const text = getTextContent(result);
  if (!text.trim()) {
    return {
      outputSummary: "Пустой ответ инструмента",
      preview: "Инструмент вернул пустой ответ."
    };
  }

  const parsed = parseJsonText(text);
  if (parsed.error || !isRecord(parsed.value)) {
    const preview = normalizeTraceText(text);

    if (name === "summarize") {
      return {
        outputSummary: `Markdown: ${text.length} симв.`,
        preview
      };
    }

    return {
      outputSummary: "Текстовый ответ",
      preview
    };
  }

  if (name === "search" && Array.isArray(parsed.value.articles)) {
    const articles = parsed.value.articles.filter(isRecord);
    const firstTitles = articles
      .map((article) => (typeof article.title === "string" ? article.title : ""))
      .filter((title) => title.trim().length > 0)
      .slice(0, 2);

    return {
      outputSummary: `Статей: ${articles.length}`,
      preview: firstTitles.length > 0 ? firstTitles.join(" · ") : "Заголовки статей не вернулись."
    };
  }

  if (name === "rankArticles" && Array.isArray(parsed.value.rankedArticles)) {
    const articles = parsed.value.rankedArticles.filter(isRecord);
    const firstTitles = articles
      .map((article) => (typeof article.title === "string" ? article.title : ""))
      .filter((title) => title.trim().length > 0)
      .slice(0, 2);
    const topScore =
      articles.length > 0 && typeof articles[0].score === "number" ? articles[0].score : null;

    return {
      outputSummary:
        topScore === null
          ? `Отранжировано статей: ${articles.length}`
          : `Отранжировано статей: ${articles.length} · топ ${topScore.toFixed(2)}`,
      preview: firstTitles.length > 0 ? firstTitles.join(" · ") : "Заголовки отранжированных статей не вернулись."
    };
  }

  if (name === "saveToFile" && typeof parsed.value.fileName === "string") {
    const fileName = parsed.value.fileName;
    const bytes = typeof parsed.value.bytes === "number" ? parsed.value.bytes : null;

    return {
      outputSummary: bytes === null ? `Сохранено: ${fileName}` : `Сохранено: ${fileName} (${bytes} байт)`,
      preview: typeof parsed.value.fileUrl === "string" ? parsed.value.fileUrl : fileName
    };
  }

  if (name === "summarize") {
    return {
      outputSummary: `Markdown: ${text.length} симв.`,
      preview: normalizeTraceText(text)
    };
  }

  return {
    outputSummary: "JSON-ответ",
    preview: normalizeTraceText(text)
  };
}

async function withOrchestrationMcpClient<T>(
  server: OrchestrationServerRegistration,
  callback: (client: Client) => Promise<T>
) {
  const env = Object.fromEntries(
    Object.entries(process.env).flatMap(([key, value]) =>
      typeof value === "string" ? [[key, value]] : []
    )
  );
  const transport = new StdioClientTransport({
    command: tsxBinary,
    args: [server.entrypoint],
    env
  });
  const client = new Client({
    name: `${server.name}-backend`,
    version: "1.0.0"
  });

  await client.connect(transport);

  try {
    return await callback(client);
  } finally {
    await client.close().catch(() => undefined);
  }
}

async function traceListTools(server: OrchestrationServerRegistration, order: number) {
  const startedAt = Date.now();

  try {
    return await withOrchestrationMcpClient(server, async (client) => {
      const result = await client.listTools();
      const { outputSummary, preview } = summarizeListToolsOutput(result);

      return {
        result,
        trace: createTraceEntry({
          phase: "discover",
          server: server.name,
          toolName: "listTools",
          reason: `Проверить доступные инструменты на ${server.name}.`,
          status: "done",
          durationMs: Date.now() - startedAt,
          inputSummary: "listTools()",
          outputSummary,
          isError: false,
          preview,
          order
        })
      };
    });
  } catch (error) {
    const errorText = error instanceof Error && error.message.trim() ? error.message : "Неизвестная MCP-ошибка.";
    return {
      result: null as { tools: Array<{ name: string }> } | null,
      trace: createTraceEntry({
        phase: "discover",
        server: server.name,
        toolName: "listTools",
        reason: `Проверить доступные инструменты на ${server.name}.`,
        status: "error",
        durationMs: Date.now() - startedAt,
        inputSummary: "listTools()",
        outputSummary: errorText,
        isError: true,
        preview: errorText,
        order
      })
    };
  }
}

async function traceCallTool(
  server: OrchestrationServerRegistration,
  toolName: Exclude<OrchestrationToolName, "listTools">,
  args: Record<string, unknown>,
  reason: string,
  order: number
) {
  const startedAt = Date.now();
  const inputSummary = summarizeCallToolInput(toolName, args);

  try {
    return await withOrchestrationMcpClient(server, async (client) => {
      const result = (await client.callTool({
        name: toolName,
        arguments: args
      })) as ToolResult;
      const { outputSummary, preview } = summarizeCallToolOutput(toolName, result);

      return {
        result,
        trace: createTraceEntry({
          phase: "call",
          server: server.name,
          toolName,
          reason,
          status: result.isError ? "error" : "done",
          durationMs: Date.now() - startedAt,
          inputSummary,
          outputSummary,
          isError: Boolean(result.isError),
          preview,
          order
        })
      };
    });
  } catch (error) {
    const errorText = error instanceof Error && error.message.trim() ? error.message : "Неизвестная MCP-ошибка.";
    return {
      result: null as ToolResult | null,
      trace: createTraceEntry({
        phase: "call",
        server: server.name,
        toolName,
        reason,
        status: "error",
        durationMs: Date.now() - startedAt,
        inputSummary,
        outputSummary: errorText,
        isError: true,
        preview: errorText,
        order
      })
    };
  }
}

function getServerRegistration(name: OrchestrationServerName) {
  const registration = orchestrationRegistry.find((server) => server.name === name);

  if (!registration) {
    throw new Error(`Unknown orchestration server: ${name}`);
  }

  return registration;
}

function summarizeServerTools(server: OrchestrationServerRegistration, tools: Array<{ name: string; description?: string }>): OrchestrationServerSummary {
  return {
    name: server.name,
    transport: "stdio",
    entrypoint: server.entrypoint,
    tools: tools.flatMap((tool) => {
      const allowed = server.tools.find((candidate) => candidate.name === tool.name);
      return allowed ? [{ name: allowed.name, description: allowed.description }] : [];
    })
  };
}

function createOrchestrationStages() {
  return [
    { name: "discover" as const, status: "pending" as const },
    { name: "search" as const, status: "pending" as const },
    { name: "rankArticles" as const, status: "pending" as const },
    { name: "summarize" as const, status: "pending" as const },
    { name: "saveToFile" as const, status: "pending" as const }
  ] satisfies OrchestrationStage[];
}

export function createFailedResearchReportResponse(
  query: string,
  lang: NewsLanguage,
  max: number,
  error: string,
  servers: OrchestrationServerSummary[] = [],
  routeTimeline: OrchestrationRouteEntry[] = [],
  stages: OrchestrationStage[] = createOrchestrationStages()
): ResearchReportResponse {
  return {
    ok: false,
    query,
    lang,
    max,
    stages,
    servers,
    routeTimeline,
    articles: [],
    rankedArticles: [],
    summary: null,
    fileName: null,
    fileUrl: null,
    error
  };
}

export function getOrchestrationResultFilePath(fileName: string) {
  return resolveResultFilePath(fileName);
}

export async function saveMarkdownToFile(markdown: string, fileNameInput?: string) {
  try {
    const fileName = createSafeMarkdownFileName(fileNameInput ?? "research-report");
    const filePath = resolveResultFilePath(fileName);

    if (!filePath) {
      return toolError("Generated file name is invalid.");
    }

    await mkdir(resultsDir, { recursive: true });
    await writeFile(filePath, `${markdown.trimEnd()}\n`, "utf8");

    return jsonToolResult({
      fileName,
      fileUrl: buildFileUrl(fileName),
      bytes: Buffer.byteLength(markdown, "utf8")
    } satisfies SaveToFileToolResult);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown file save error.";
    return toolError(message);
  }
}

async function fetchNews(query: string, lang: NewsLanguage, max: number) {
  if (!gnewsApiKey) {
    return toolError("GNEWS_API_KEY is not configured.");
  }

  try {
    const response = await fetch(buildSearchUrl(query, lang, max), {
      headers: {
        Accept: "application/json"
      }
    });
    const rawBody = await response.text();
    let payload: unknown = null;

    if (rawBody.trim()) {
      try {
        payload = JSON.parse(rawBody);
      } catch {
        payload = rawBody;
      }
    }

    if (!response.ok) {
      return toolError(getProviderErrorMessage(response.status, payload));
    }

    if (!isRecord(payload) || !Array.isArray(payload.articles)) {
      return toolError("GNews returned an unexpected response shape.");
    }

    const articles = payload.articles.flatMap((article) => {
      const normalized = normalizeArticle(article);
      return normalized ? [normalized] : [];
    });

    return jsonToolResult({
      query,
      lang,
      max,
      articles
    } satisfies SearchToolResult);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown GNews error.";
    return toolError(message);
  }
}

function rankArticles(query: string, articles: NewsArticle[]) {
  const queryTerms = getTextTokens(query);
  const bounds = getArticleRecencyBounds(articles);

  const rankedArticles = articles
    .map((article, position) => {
      const { score, matchedTerms } = scoreArticle(article, queryTerms, bounds, position);
      const reasonParts = [
        matchedTerms.length > 0 ? `matched ${matchedTerms.join(", ")}` : "no direct term match",
        position === 0 ? "source order boost" : `position ${position + 1}`,
        Number.isFinite(Date.parse(article.publishedAt)) ? "recency applied" : "no date bonus"
      ];

      return {
        ...article,
        score,
        matchedTerms,
        position,
        reason: reasonParts.join(" · ")
      };
    })
    .sort((left, right) => {
      if (right.score !== left.score) {
        return right.score - left.score;
      }

      const rightDate = Date.parse(right.publishedAt);
      const leftDate = Date.parse(left.publishedAt);
      if (Number.isFinite(rightDate) && Number.isFinite(leftDate) && rightDate !== leftDate) {
        return rightDate - leftDate;
      }

      if (left.position !== right.position) {
        return left.position - right.position;
      }

      return left.title.localeCompare(right.title);
    });

  return {
    query,
    rankedArticles
  } satisfies RankArticlesToolResult;
}

function buildSummarizePrompt(query: string, articles: SummarizeArticleInput[], lang: NewsLanguage) {
  const languageLabel = lang === "ru" ? "русском" : "English";
  const articleBlock = JSON.stringify(articles, null, 2);

  return [
    lang === "ru"
      ? "Суммируй новостную подборку строго по предоставленным статьям."
      : "Summarize the news selection using only the provided articles.",
    lang === "ru"
      ? "Верни ответ на русском в Markdown, без выдуманных фактов."
      : "Return the answer in English as Markdown, without inventing facts.",
    lang === "ru"
      ? "Нужны 3-5 буллетов краткого вывода и затем список источников."
      : "Include 3-5 bullet points and then a source list.",
    `Запрос: ${query}`,
    `Язык ответа: ${languageLabel}`,
    `Статьи:\n${articleBlock}`
  ].join("\n\n");
}

async function summarizeNews(query: string, articles: SummarizeArticleInput[], lang: NewsLanguage) {
  if (!deepseekApiKey) {
    return toolError("DEEPSEEK_API_KEY is not configured.");
  }

  try {
    const client = createDeepSeekClient(deepseekApiKey);
    const completion = await client.chat.completions.create({
      model: deepseekModel,
      messages: [
        {
          role: "system",
          content:
            lang === "ru"
              ? "Ты краткий новостной аналитик. Пиши аккуратный Markdown и опирайся только на входные статьи."
              : "You are a concise news analyst. Write clean Markdown and use only the provided articles."
        },
        {
          role: "user",
          content: buildSummarizePrompt(query, articles, lang)
        }
      ],
      stream: false,
      thinking: {
        type: "disabled"
      }
    } as Parameters<typeof client.chat.completions.create>[0] & {
      stream: false;
      thinking: {
        type: "disabled";
      };
    });

    const summary = completion.choices[0]?.message?.content?.trim();

    if (!summary) {
      return toolError("DeepSeek returned an empty summary.");
    }

    return textToolResult(summary);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";
    return toolError(message);
  }
}

function createNewsServer() {
  const server = new McpServer({
    name: "news-server",
    version: "1.0.0"
  });
  const registerTool = server.registerTool.bind(server) as any;

  registerTool(
    "search",
    {
      description: "Search recent news with GNews and return normalized article fields.",
      inputSchema: searchInputSchema
    },
    async (args: unknown) => {
      const input = searchInputSchema.parse(args);
      return fetchNews(input.query, input.lang, input.max);
    }
  );

  return server;
}

function createAnalysisServer() {
  const server = new McpServer({
    name: "analysis-server",
    version: "1.0.0"
  });
  const registerTool = server.registerTool.bind(server) as any;

  registerTool(
    "rankArticles",
    {
      description: "Rank article relevance deterministically using query match, recency, and position.",
      inputSchema: rankArticlesInputSchema
    },
    async (args: unknown) => {
      const input = rankArticlesInputSchema.parse(args);
      return jsonToolResult(rankArticles(input.query, input.articles));
    }
  );

  registerTool(
    "summarize",
    {
      description: "Summarize ranked articles into Markdown using DeepSeek.",
      inputSchema: summarizeInputSchema
    },
    async (args: unknown) => {
      const input = summarizeInputSchema.parse(args);
      return summarizeNews(input.query, input.articles, input.lang);
    }
  );

  return server;
}

function createFilesServer() {
  const server = new McpServer({
    name: "files-server",
    version: "1.0.0"
  });
  const registerTool = server.registerTool.bind(server) as any;

  registerTool(
    "saveToFile",
    {
      description: "Save Markdown into server/data/mcp-results with a safe .md filename.",
      inputSchema: saveToFileInputSchema
    },
    async (args: unknown) => {
      const input = saveToFileInputSchema.parse(args);
      return saveMarkdownToFile(input.markdown, input.fileName);
    }
  );

  return server;
}

function createServerFromName(serverName: OrchestrationServerName) {
  if (serverName === "news-server") {
    return createNewsServer();
  }

  if (serverName === "analysis-server") {
    return createAnalysisServer();
  }

  return createFilesServer();
}

function getServerDefinition(name: OrchestrationServerName) {
  const server = orchestrationRegistry.find((candidate) => candidate.name === name);

  if (!server) {
    throw new Error(`Unknown orchestration server: ${name}`);
  }

  return server;
}

function createStageMap() {
  return new Map<OrchestrationStage["name"], OrchestrationStage>(createOrchestrationStages().map((stage) => [stage.name, stage]));
}

function stageDone(stageMap: Map<OrchestrationStage["name"], OrchestrationStage>, name: OrchestrationStage["name"], detail?: string) {
  stageMap.set(name, {
    name,
    status: "done",
    detail
  });
}

function stageRunning(stageMap: Map<OrchestrationStage["name"], OrchestrationStage>, name: OrchestrationStage["name"], detail?: string) {
  stageMap.set(name, {
    name,
    status: "running",
    detail
  });
}

function stageError(stageMap: Map<OrchestrationStage["name"], OrchestrationStage>, name: OrchestrationStage["name"], detail: string) {
  stageMap.set(name, {
    name,
    status: "error",
    detail
  });
}

function finalizeStages(stageMap: Map<OrchestrationStage["name"], OrchestrationStage>) {
  return createOrchestrationStages().map((stage) => stageMap.get(stage.name) ?? stage);
}

function getExpectedTools(server: OrchestrationServerRegistration) {
  return server.tools.map((tool) => tool.name).sort();
}

function validateDiscoveryResult(discovered: OrchestrationToolsResponse): DiscoveryValidationResult {
  const serversByName = new Map(discovered.servers.map((server) => [server.name, server]));
  const traceByServer = new Map(
    discovered.routeTimeline
      .filter((entry) => entry.phase === "discover")
      .map((entry) => [entry.server, entry])
  );

  for (const registration of orchestrationRegistry) {
    const server = serversByName.get(registration.name);
    const trace = traceByServer.get(registration.name);
    const expectedTools = getExpectedTools(registration);
    const actualTools = (server?.tools ?? []).map((tool) => tool.name).sort();

    if (!trace || trace.status !== "done" || trace.isError) {
      return {
        ok: false,
        error: `Не удалось проверить инструменты на ${registration.name}.`,
        failedServer: registration.name,
        servers: discovered.servers
      };
    }

    if (actualTools.length !== expectedTools.length || actualTools.some((tool, index) => tool !== expectedTools[index])) {
      return {
        ok: false,
        error: `Discovery на ${registration.name} не подтвердил ожидаемые инструменты.`,
        failedServer: registration.name,
        servers: discovered.servers
      };
    }
  }

  return {
    ok: true,
    servers: discovered.servers
  };
}

function getDecisionStageName(toolName: OrchestrationDecisionToolName): Exclude<OrchestrationStage["name"], "discover"> {
  if (toolName === "search") {
    return "search";
  }

  if (toolName === "rankArticles") {
    return "rankArticles";
  }

  if (toolName === "summarize") {
    return "summarize";
  }

  return "saveToFile";
}

function getDecisionTargetLabel(target: OrchestrationDecisionTarget) {
  return `${target.server}.${target.toolName}`;
}

function getDiscoveredDecisionTargets(servers: OrchestrationServerSummary[]) {
  return servers.flatMap((server) =>
    server.tools.flatMap((tool) =>
      tool.name === "listTools"
        ? []
        : [
            {
              server: server.name,
              toolName: tool.name,
              description: tool.description ?? ""
            }
          ]
    )
  );
}

function getFallbackDecisionTarget(state: OrchestrationFlowState): OrchestrationDecisionTarget {
  if (state.articles.length === 0) {
    return {
      server: "news-server",
      toolName: "search"
    };
  }

  if (state.rankedArticles.length === 0) {
    return {
      server: "analysis-server",
      toolName: "rankArticles"
    };
  }

  if (!state.summary) {
    return {
      server: "analysis-server",
      toolName: "summarize"
    };
  }

  return {
    server: "files-server",
    toolName: "saveToFile"
  };
}

function summarizeDecisionState(state: OrchestrationFlowState) {
  return [
    `статей=${state.articles.length}`,
    `ранжировано=${state.rankedArticles.length}`,
    `сводка=${state.summary ? "есть" : "нет"}`,
    `файл=${state.fileName ?? "нет"}`
  ].join(" · ");
}

function getDecisionStateForPrompt(query: string, lang: NewsLanguage, max: number, state: OrchestrationFlowState) {
  return {
    goal: "Собрать новостной отчет: получить статьи, ранжировать их, сделать сводку и сохранить Markdown-файл.",
    query,
    lang,
    max,
    articleCount: state.articles.length,
    articleTitles: state.articles.slice(0, 3).map((article) => article.title),
    rankedArticleCount: state.rankedArticles.length,
    rankedArticleTitles: state.rankedArticles.slice(0, 3).map((article) => article.title),
    hasSummary: Boolean(state.summary),
    summaryChars: state.summary?.length ?? 0,
    savedFileName: state.fileName,
    completedTools: state.completedTools
  };
}

function parseDeepSeekDecisionText(rawText: string) {
  const direct = parseJsonText(rawText.trim());

  if (!direct.error) {
    return direct;
  }

  const fenced = rawText.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    const parsedFence = parseJsonText(fenced[1].trim());

    if (!parsedFence.error) {
      return parsedFence;
    }
  }

  const start = rawText.indexOf("{");
  const end = rawText.lastIndexOf("}");

  if (start >= 0 && end > start) {
    return parseJsonText(rawText.slice(start, end + 1));
  }

  return direct;
}

function normalizeDeepSeekDecision(value: unknown): OrchestrationDecision | null {
  if (!isRecord(value)) {
    return null;
  }

  if (
    value.server !== "news-server" &&
    value.server !== "analysis-server" &&
    value.server !== "files-server"
  ) {
    return null;
  }

  if (
    value.toolName !== "search" &&
    value.toolName !== "rankArticles" &&
    value.toolName !== "summarize" &&
    value.toolName !== "saveToFile"
  ) {
    return null;
  }

  if (typeof value.reason !== "string" || !value.reason.trim()) {
    return null;
  }

  return {
    server: value.server,
    toolName: value.toolName,
    reason: normalizeTraceText(value.reason, 220)
  };
}

function validateDeepSeekDecision(
  decision: OrchestrationDecision,
  servers: OrchestrationServerSummary[],
  state: OrchestrationFlowState
) {
  const discoveredTargets = new Set(
    getDiscoveredDecisionTargets(servers).map((target) =>
      getDecisionTargetLabel({
        server: target.server,
        toolName: target.toolName
      })
    )
  );
  const targetLabel = getDecisionTargetLabel(decision);

  if (!discoveredTargets.has(targetLabel)) {
    return `${targetLabel} не найден в discovered registry.`;
  }

  if (decision.toolName === "search") {
    return state.articles.length === 0 ? null : "Статьи уже получены, повторный поиск не нужен.";
  }

  if (decision.toolName === "rankArticles") {
    if (state.articles.length === 0) {
      return "Нельзя ранжировать статьи до поиска.";
    }

    return state.rankedArticles.length === 0 ? null : "Статьи уже отранжированы.";
  }

  if (decision.toolName === "summarize") {
    if (state.rankedArticles.length === 0) {
      return "Нельзя делать сводку до ранжирования.";
    }

    return state.summary ? "Сводка уже создана." : null;
  }

  if (!state.summary) {
    return "Нельзя сохранять файл до создания сводки.";
  }

  return state.fileName ? "Файл уже сохранен." : null;
}

function buildDeepSeekDecisionPrompt(params: {
  query: string;
  lang: NewsLanguage;
  max: number;
  servers: OrchestrationServerSummary[];
  state: OrchestrationFlowState;
  feedback: string | null;
}) {
  const availableTools = getDiscoveredDecisionTargets(params.servers).map((target) => ({
    server: target.server,
    toolName: target.toolName,
    description: target.description
  }));
  const currentState = getDecisionStateForPrompt(params.query, params.lang, params.max, params.state);

  return [
    "Ты агент-оркестратор MCP. Твоя задача — выбрать ровно один следующий MCP-инструмент для выполнения новостного workflow.",
    "Backend не выбирает инструмент за тебя: он только проверит, что выбранный инструмент существует и подходит текущему состоянию, а затем выполнит его.",
    "Доступные инструменты:",
    JSON.stringify(availableTools, null, 2),
    "Текущее состояние workflow:",
    JSON.stringify(currentState, null, 2),
    "Правила выбора:",
    "- Если статей еще нет, нужен поиск.",
    "- Если статьи уже есть, но ранжирования нет, нужно ранжирование.",
    "- Если ранжирование уже есть, но сводки нет, нужна сводка.",
    "- Если сводка уже есть, но файл не сохранен, нужно сохранение.",
    "- Не выбирай инструмент, у которого еще нет входных данных.",
    "- Не повторяй уже выполненный шаг.",
    params.feedback ? `Предыдущий ответ был отклонен: ${params.feedback}` : "",
    "Верни только JSON без Markdown: {\"server\":\"news-server|analysis-server|files-server\",\"toolName\":\"search|rankArticles|summarize|saveToFile\",\"reason\":\"кратко объясни выбор на русском\"}"
  ].filter(Boolean).join("\n\n");
}

async function traceDeepSeekDecision(params: {
  query: string;
  lang: NewsLanguage;
  max: number;
  servers: OrchestrationServerSummary[];
  state: OrchestrationFlowState;
  order: number;
}) {
  const startedAt = Date.now();
  const fallbackTarget = getFallbackDecisionTarget(params.state);
  const inputSummary = summarizeDecisionState(params.state);
  const attempts: DeepSeekDecisionAttempt[] = [];

  if (!deepseekApiKey) {
    const error = "DEEPSEEK_API_KEY не настроен для выбора MCP-инструмента.";
    return {
      decision: null as OrchestrationDecision | null,
      error,
      trace: createTraceEntry({
        phase: "decide",
        server: fallbackTarget.server,
        toolName: fallbackTarget.toolName,
        reason: "DeepSeek должен выбрать следующий MCP-инструмент.",
        status: "error",
        durationMs: Date.now() - startedAt,
        inputSummary,
        outputSummary: error,
        isError: true,
        preview: error,
        order: params.order,
        deepSeekDialog: {
          attempts
        }
      })
    };
  }

  const client = createDeepSeekClient(deepseekApiKey);
  let feedback: string | null = null;
  let lastPreview = "";

  for (let attempt = 1; attempt <= DEEPSEEK_DECISION_ATTEMPTS; attempt += 1) {
    const request: DeepSeekDecisionRequest = {
      model: deepseekModel,
      messages: [
        {
          role: "system",
          content: "Ты строгий MCP-оркестратор. Выбирай следующий tool только из discovered registry и отвечай валидным JSON."
        },
        {
          role: "user",
          content: buildDeepSeekDecisionPrompt({
            query: params.query,
            lang: params.lang,
            max: params.max,
            servers: params.servers,
            state: params.state,
            feedback
          })
        }
      ],
      response_format: {
        type: "json_object"
      },
      stream: false,
      temperature: 0,
      thinking: {
        type: "disabled"
      }
    };

    const completion = (await client.chat.completions.create(
      request as Parameters<typeof client.chat.completions.create>[0]
    )) as {
      choices: Array<{
        message?: {
          content?: string | null;
        };
      }>;
    };

    const rawText = completion.choices[0]?.message?.content?.trim() ?? "";
    lastPreview = rawText ? normalizeTraceText(rawText, 220) : "DeepSeek вернул пустой ответ.";
    const parsed = parseDeepSeekDecisionText(rawText);
    const response: DeepSeekDecisionResponse = {
      attempt,
      rawContent: rawText,
      parsedJson: parsed.error ? null : parsed.value,
      parsedDecision: null
    };
    const validation: DeepSeekDecisionValidation = {
      accepted: false
    };

    if (parsed.error) {
      response.error = parsed.error;
      attempts.push({
        attempt,
        request,
        response,
        validation
      });
      feedback = parsed.error;
      continue;
    }

    const decision = normalizeDeepSeekDecision(parsed.value);
    response.parsedDecision = decision;

    if (!decision) {
      validation.error = "Ответ DeepSeek не содержит корректные server, toolName и reason.";
      attempts.push({
        attempt,
        request,
        response,
        validation
      });
      feedback = "Ответ DeepSeek не содержит корректные server, toolName и reason.";
      continue;
    }

    const validationError = validateDeepSeekDecision(decision, params.servers, params.state);

    if (validationError) {
      validation.error = validationError;
      attempts.push({
        attempt,
        request,
        response,
        validation
      });
      feedback = validationError;
      continue;
    }

    validation.accepted = true;
    validation.reason = decision.reason;
    validation.selectedTarget = {
      server: decision.server,
      toolName: decision.toolName
    };
    attempts.push({
      attempt,
      request,
      response,
      validation
    });

    const targetLabel = getDecisionTargetLabel(decision);

    return {
      decision,
      error: null as string | null,
      trace: createTraceEntry({
        phase: "decide",
        server: decision.server,
        toolName: decision.toolName,
        reason: `DeepSeek выбрал ${targetLabel}. ${decision.reason}`,
        status: "done",
        durationMs: Date.now() - startedAt,
        inputSummary,
        outputSummary: `DeepSeek выбрал ${targetLabel}`,
        isError: false,
        preview: decision.reason,
        order: params.order,
        deepSeekDialog: {
          attempts
        }
      })
    };
  }

  const error = feedback ?? "DeepSeek не выбрал допустимый MCP-инструмент.";

  return {
    decision: null as OrchestrationDecision | null,
    error,
    trace: createTraceEntry({
      phase: "decide",
      server: fallbackTarget.server,
      toolName: fallbackTarget.toolName,
      reason: "DeepSeek должен выбрать следующий MCP-инструмент.",
      status: "error",
      durationMs: Date.now() - startedAt,
      inputSummary,
      outputSummary: error,
      isError: true,
      preview: lastPreview || error,
      order: params.order,
      deepSeekDialog: {
        attempts
      }
    })
  };
}

export async function listOrchestrationTools() {
  const servers: OrchestrationServerSummary[] = [];
  const routeTimeline: OrchestrationRouteEntry[] = [];

  for (const [index, registration] of orchestrationRegistry.entries()) {
    const discovery = await traceListTools(registration, index + 1);
    routeTimeline.push(discovery.trace);

    if (discovery.result) {
      servers.push(summarizeServerTools(registration, discovery.result.tools));
    } else {
      servers.push({
        name: registration.name,
        transport: "stdio",
        entrypoint: registration.entrypoint,
        tools: []
      });
    }
  }

  return {
    servers,
    routeTimeline
  } satisfies OrchestrationToolsResponse;
}

export async function runResearchReport(query: string, lang: NewsLanguage, max: number): Promise<ResearchReportResponse> {
  const stageMap = createStageMap();
  const routeTimeline: OrchestrationRouteEntry[] = [];
  const discovered = await listOrchestrationTools();
  routeTimeline.push(...discovered.routeTimeline);
  const discoveryValidation = validateDiscoveryResult(discovered);
  const fail = (stageName: OrchestrationStage["name"], detail: string) => {
    stageError(stageMap, stageName, detail);
    return createFailedResearchReportResponse(
      query,
      lang,
      max,
      detail,
      discoveryValidation.servers,
      routeTimeline,
      finalizeStages(stageMap)
    );
  };

  if (!discoveryValidation.ok) {
    routeTimeline.push(
      createTraceEntry({
        phase: "discover",
        server: discoveryValidation.failedServer,
        toolName: "listTools",
        reason: `Перед маршрутизацией нужно подтвердить инструменты на ${discoveryValidation.failedServer}.`,
        status: "error",
        durationMs: 0,
        inputSummary: "проверить обнаруженный реестр",
        outputSummary: discoveryValidation.error,
        isError: true,
        preview: discoveryValidation.error,
        order: routeTimeline.length + 1
      })
    );
    return fail("discover", discoveryValidation.error);
  }

  stageDone(stageMap, "discover", `Серверов обнаружено: ${discoveryValidation.servers.length}`);

  const servers = discoveryValidation.servers;
  const state: OrchestrationFlowState = {
    articles: [],
    rankedArticles: [],
    summary: null,
    fileName: null,
    completedTools: []
  };
  let fileUrl: string | null = null;

  for (let stepIndex = 0; stepIndex < 4; stepIndex += 1) {
    const decisionAttempt = await traceDeepSeekDecision({
      query,
      lang,
      max,
      servers,
      state,
      order: routeTimeline.length + 1
    });
    routeTimeline.push(decisionAttempt.trace);

    if (!decisionAttempt.decision) {
      return fail(
        getDecisionStageName(decisionAttempt.trace.toolName as OrchestrationDecisionToolName),
        decisionAttempt.error ?? "DeepSeek не выбрал допустимый MCP-инструмент."
      );
    }

    const decision = decisionAttempt.decision;
    const targetLabel = getDecisionTargetLabel(decision);
    const stageName = getDecisionStageName(decision.toolName);
    const callReason = `Выполняем выбор DeepSeek: ${decision.reason}`;
    stageRunning(stageMap, stageName, `DeepSeek выбрал ${targetLabel}`);

    if (decision.toolName === "search") {
      const searchAttempt = await traceCallTool(
        getServerDefinition(decision.server),
        decision.toolName,
        { query, lang, max },
        callReason,
        routeTimeline.length + 1
      );
      routeTimeline.push(searchAttempt.trace);
      const searchResult = searchAttempt.result;

      if (!searchResult || searchResult.isError) {
        const message = searchResult ? getTextContent(searchResult) : "";
        return fail("search", message || "Поиск GNews завершился ошибкой.");
      }

      const searchPayloadText = getTextContent(searchResult);
      if (!searchPayloadText.trim()) {
        return fail("search", "Поиск GNews вернул пустой ответ.");
      }

      const searchParsed = parseJsonText(searchPayloadText);
      if (searchParsed.error || !isRecord(searchParsed.value) || !Array.isArray(searchParsed.value.articles)) {
        return fail("search", searchParsed.error || "Поиск GNews вернул неожиданный формат ответа.");
      }

      const searchPayload = searchParsed.value as SearchToolResult;
      state.articles = searchPayload.articles;

      if (state.articles.length === 0) {
        return fail("search", "GNews не вернул статьи.");
      }

      state.completedTools.push(targetLabel);
      stageDone(stageMap, "search", `Статей: ${state.articles.length}`);
      continue;
    }

    if (decision.toolName === "rankArticles") {
      const rankAttempt = await traceCallTool(
        getServerDefinition(decision.server),
        decision.toolName,
        { query, articles: state.articles },
        callReason,
        routeTimeline.length + 1
      );
      routeTimeline.push(rankAttempt.trace);
      const rankResult = rankAttempt.result;

      if (!rankResult || rankResult.isError) {
        const message = rankResult ? getTextContent(rankResult) : "";
        return fail("rankArticles", message || "Ранжирование статей завершилось ошибкой.");
      }

      const rankPayloadText = getTextContent(rankResult);
      if (!rankPayloadText.trim()) {
        return fail("rankArticles", "rankArticles вернул пустой ответ.");
      }

      const rankParsed = parseJsonText(rankPayloadText);
      if (
        rankParsed.error ||
        !isRecord(rankParsed.value) ||
        !Array.isArray(rankParsed.value.rankedArticles)
      ) {
        return fail("rankArticles", rankParsed.error || "rankArticles вернул неожиданный формат ответа.");
      }

      const rankPayload = rankParsed.value as RankArticlesToolResult;
      state.rankedArticles = rankPayload.rankedArticles;
      if (state.rankedArticles.length === 0) {
        return fail("rankArticles", "rankArticles не вернул отранжированные статьи.");
      }

      state.completedTools.push(targetLabel);
      stageDone(stageMap, "rankArticles", `Топовый балл ${state.rankedArticles[0].score.toFixed(2)}`);
      continue;
    }

    if (decision.toolName === "summarize") {
      const summarizeAttempt = await traceCallTool(
        getServerDefinition(decision.server),
        decision.toolName,
        { query, articles: state.rankedArticles, lang },
        callReason,
        routeTimeline.length + 1
      );
      routeTimeline.push(summarizeAttempt.trace);
      const summarizeResult = summarizeAttempt.result;

      if (!summarizeResult || summarizeResult.isError) {
        const message = summarizeResult ? getTextContent(summarizeResult) : "";
        return fail("summarize", message || "Суммаризация завершилась ошибкой.");
      }

      state.summary = getTextContent(summarizeResult).trim();
      if (!state.summary) {
        return fail("summarize", "DeepSeek вернул пустую сводку.");
      }

      state.completedTools.push(targetLabel);
      stageDone(stageMap, "summarize", `Символов: ${state.summary.length}`);
      continue;
    }

    const saveAttempt = await traceCallTool(
      getServerDefinition(decision.server),
      decision.toolName,
      {
        markdown: state.summary ?? "",
        fileName: query
      },
      callReason,
      routeTimeline.length + 1
    );
    routeTimeline.push(saveAttempt.trace);
    const saveResult = saveAttempt.result;

    if (!saveResult || saveResult.isError) {
      const message = saveResult ? getTextContent(saveResult) : "";
      return fail("saveToFile", message || "Сохранение сводки завершилось ошибкой.");
    }

    const savePayloadText = getTextContent(saveResult);
    if (!savePayloadText.trim()) {
      return fail("saveToFile", "saveToFile вернул пустой ответ.");
    }

    const saveParsed = parseJsonText(savePayloadText);
    if (
      saveParsed.error ||
      !isRecord(saveParsed.value) ||
      typeof saveParsed.value.fileName !== "string" ||
      typeof saveParsed.value.fileUrl !== "string"
    ) {
      return fail("saveToFile", saveParsed.error || "saveToFile вернул неожиданный формат ответа.");
    }

    const savePayload = saveParsed.value as SaveToFileToolResult;
    state.fileName = savePayload.fileName;
    fileUrl = savePayload.fileUrl;
    state.completedTools.push(targetLabel);
    stageDone(stageMap, "saveToFile", state.fileName);

    return {
      ok: true,
      query,
      lang,
      max,
      stages: finalizeStages(stageMap),
      servers,
      routeTimeline,
      articles: state.articles,
      rankedArticles: state.rankedArticles,
      summary: state.summary,
      fileName: state.fileName,
      fileUrl
    };
  }

  return fail("saveToFile", "DeepSeek не завершил workflow за допустимое число шагов.");
}

export function createOrchestrationServerByName(name: OrchestrationServerName) {
  return createServerFromName(name);
}

export async function runOrchestrationServer(name: OrchestrationServerName) {
  const server = createServerFromName(name);
  await server.connect(new StdioServerTransport());
}
