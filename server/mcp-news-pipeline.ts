import "dotenv/config";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { mkdir, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createDeepSeekClient } from "./deepseek-client.js";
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

export type McpTraceOperation = "listTools" | "callTool";

export type McpTraceEntry = {
  id: string;
  operation: McpTraceOperation;
  toolName: "search" | "summarize" | "saveToFile" | null;
  server: "news-pipeline";
  transport: "stdio";
  status: "done" | "error";
  durationMs: number;
  inputSummary: string;
  outputSummary: string;
  isError: boolean;
  preview: string;
};

type ToolCallResult = Awaited<ReturnType<Client["callTool"]>>;
type ListToolsResult = Awaited<ReturnType<Client["listTools"]>>;

export type NewsPipelineStage = {
  name: "search" | "summarize" | "saveToFile";
  status: "pending" | "running" | "done" | "error";
  detail?: string;
};

export type NewsPipelineResponse = {
  ok: boolean;
  query: string;
  lang: NewsLanguage;
  max: number;
  stages: NewsPipelineStage[];
  articles: NewsArticle[];
  summary: string | null;
  fileName: string | null;
  fileUrl: string | null;
  mcpTrace: McpTraceEntry[];
  error?: string;
};

const serverDir = dirname(fileURLToPath(import.meta.url));
const repoRootDir = dirname(serverDir);
const tsxBinary = process.platform === "win32"
  ? join(repoRootDir, "node_modules", ".bin", "tsx.cmd")
  : join(repoRootDir, "node_modules", ".bin", "tsx");
const mcpServerEntry = join(serverDir, "mcp-news-pipeline-server.ts");
const resultsDir = join(serverDir, "data", "mcp-results");
export const newsPipelineResultsDir = resultsDir;
const resultFileNamePattern = /^[a-zA-Z0-9][a-zA-Z0-9._-]*\.md$/;
const defaultNewsLanguage = normalizeNewsLanguage(process.env.GNEWS_DEFAULT_LANG) ?? "ru";
const gnewsApiKey = process.env.GNEWS_API_KEY?.trim() || null;
const deepseekApiKey = process.env.DEEPSEEK_API_KEY?.trim() || null;
const deepseekModel = process.env.DEEPSEEK_MODEL?.trim() || "deepseek-v4-flash";
const MAX_NEWS_RESULTS = 20;

const newsLanguageSchema = z.enum(["ru", "en"]);
const searchInputSchema = z.object({
  query: z.string().trim().min(1, "query is required"),
  lang: newsLanguageSchema.default(defaultNewsLanguage),
  max: z.number().int().min(1).max(MAX_NEWS_RESULTS).default(10)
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
      })
    })
  ).min(1, "articles are required"),
  lang: newsLanguageSchema.default(defaultNewsLanguage)
});
const saveToFileInputSchema = z.object({
  markdown: z.string().min(1, "markdown is required"),
  fileName: z.string().trim().min(1).optional()
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function normalizeNewsLanguage(value: unknown): NewsLanguage | null {
  return value === "ru" || value === "en" ? value : null;
}

function normalizeLanguage(value: string | null | undefined) {
  return normalizeNewsLanguage(value) ?? "ru";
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

function createPipelineStages() {
  return [
    { name: "search" as const, status: "pending" as const },
    { name: "summarize" as const, status: "pending" as const },
    { name: "saveToFile" as const, status: "pending" as const }
  ] satisfies NewsPipelineStage[];
}

function createId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function createEmptyMcpTrace() {
  return [] as McpTraceEntry[];
}

function createMcpTraceId() {
  return createId();
}

function normalizeTraceText(value: string, maxLength = 180) {
  const compact = value.replace(/\s+/g, " ").trim();

  if (compact.length <= maxLength) {
    return compact;
  }

  return `${compact.slice(0, maxLength - 1)}…`;
}

function getTracePreviewFromError(error: unknown) {
  if (error instanceof Error && error.message.trim()) {
    return normalizeTraceText(error.message);
  }

  return "Unknown MCP error.";
}

function summarizeListToolsOutput(result: ListToolsResult) {
  const toolNames = result.tools
    .map((tool) => tool.name)
    .filter((toolName): toolName is "search" | "summarize" | "saveToFile" =>
      toolName === "search" || toolName === "summarize" || toolName === "saveToFile"
    );

  return {
    outputSummary: `${toolNames.length} tools discovered`,
    preview: toolNames.length > 0 ? toolNames.join(", ") : "No tools were returned."
  };
}

function summarizeCallToolInput(name: "search" | "summarize" | "saveToFile", args: Record<string, unknown>) {
  if (name === "search") {
    const query = typeof args.query === "string" ? normalizeTraceText(args.query, 80) : "n/a";
    const lang = args.lang === "ru" || args.lang === "en" ? args.lang : "n/a";
    const max = typeof args.max === "number" ? args.max : "n/a";
    return `query="${query}" · lang=${lang} · max=${max}`;
  }

  if (name === "summarize") {
    const query = typeof args.query === "string" ? normalizeTraceText(args.query, 80) : "n/a";
    const lang = args.lang === "ru" || args.lang === "en" ? args.lang : "n/a";
    const articleCount = Array.isArray(args.articles) ? args.articles.length : "n/a";
    return `query="${query}" · articles=${articleCount} · lang=${lang}`;
  }

  const markdown = typeof args.markdown === "string" ? args.markdown.length : "n/a";
  const fileName = typeof args.fileName === "string" ? normalizeTraceText(args.fileName, 80) : "auto";
  return `markdown=${markdown} chars · fileName=${fileName}`;
}

function summarizeCallToolOutput(name: "search" | "summarize" | "saveToFile", result: ToolResult) {
  if (result.isError) {
    const message = getTextContent(result as ToolCallResult);
    const preview = message ? normalizeTraceText(message) : "Tool returned an error.";
    return {
      outputSummary: preview,
      preview
    };
  }

  const text = getTextContent(result as ToolCallResult);
  if (!text.trim()) {
    return {
      outputSummary: "Empty tool response",
      preview: "Tool returned an empty response."
    };
  }

  const parsed = parseJsonText(text);
  if (parsed.error || !isRecord(parsed.value)) {
    const preview = normalizeTraceText(text);
    if (name === "summarize") {
      return {
        outputSummary: `${text.length} chars of Markdown`,
        preview
      };
    }

    return {
      outputSummary: "Text response",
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
      outputSummary: `${articles.length} articles`,
      preview: firstTitles.length > 0 ? firstTitles.join(" · ") : "No article titles were returned."
    };
  }

  if (name === "saveToFile" && typeof parsed.value.fileName === "string") {
    const fileName = parsed.value.fileName;
    const bytes = typeof parsed.value.bytes === "number" ? parsed.value.bytes : null;

    return {
      outputSummary: bytes === null ? `saved ${fileName}` : `saved ${fileName} (${bytes} bytes)`,
      preview: typeof parsed.value.fileUrl === "string" ? parsed.value.fileUrl : fileName
    };
  }

  if (name === "summarize") {
    return {
      outputSummary: `${text.length} chars of Markdown`,
      preview: normalizeTraceText(text)
    };
  }

  return {
    outputSummary: "JSON response",
    preview: normalizeTraceText(text)
  };
}

function createMcpTraceEntry(params: {
  operation: McpTraceOperation;
  toolName: "search" | "summarize" | "saveToFile" | null;
  status: "done" | "error";
  durationMs: number;
  inputSummary: string;
  outputSummary: string;
  isError: boolean;
  preview: string;
}): McpTraceEntry {
  return {
    id: createMcpTraceId(),
    operation: params.operation,
    toolName: params.toolName,
    server: "news-pipeline",
    transport: "stdio",
    status: params.status,
    durationMs: Math.max(0, Math.round(params.durationMs)),
    inputSummary: normalizeTraceText(params.inputSummary, 220),
    outputSummary: normalizeTraceText(params.outputSummary, 220),
    isError: params.isError,
    preview: normalizeTraceText(params.preview, 220)
  };
}

async function traceListTools(client: Client) {
  const startedAt = Date.now();

  try {
    const result = await client.listTools();
    const { outputSummary, preview } = summarizeListToolsOutput(result);

    return {
      result,
      trace: createMcpTraceEntry({
        operation: "listTools",
        toolName: null,
        status: "done",
        durationMs: Date.now() - startedAt,
        inputSummary: "Discover available MCP tools from the news-pipeline server.",
        outputSummary,
        isError: false,
        preview
      })
    };
  } catch (error) {
    const errorText = getTracePreviewFromError(error);

    return {
      result: null as ListToolsResult | null,
      trace: createMcpTraceEntry({
        operation: "listTools",
        toolName: null,
        status: "error",
        durationMs: Date.now() - startedAt,
        inputSummary: "Discover available MCP tools from the news-pipeline server.",
        outputSummary: errorText,
        isError: true,
        preview: errorText
      })
    };
  }
}

async function traceCallTool(
  client: Client,
  toolName: "search" | "summarize" | "saveToFile",
  args: Record<string, unknown>
) {
  const startedAt = Date.now();
  const inputSummary = summarizeCallToolInput(toolName, args);

  try {
    const result = await client.callTool({
      name: toolName,
      arguments: args
    });
    const { outputSummary, preview } = summarizeCallToolOutput(toolName, result as ToolResult);

    return {
      result,
      trace: createMcpTraceEntry({
        operation: "callTool",
        toolName,
        status: result.isError ? "error" : "done",
        durationMs: Date.now() - startedAt,
        inputSummary,
        outputSummary,
        isError: Boolean(result.isError),
        preview
      })
    };
  } catch (error) {
    const errorText = getTracePreviewFromError(error);

    return {
      result: null as ToolCallResult | null,
      trace: createMcpTraceEntry({
        operation: "callTool",
        toolName,
        status: "error",
        durationMs: Date.now() - startedAt,
        inputSummary,
        outputSummary: errorText,
        isError: true,
        preview: errorText
      })
    };
  }
}

export function createFailedNewsPipelineResponse(
  query: string,
  lang: NewsLanguage,
  max: number,
  error: string,
  mcpTrace: McpTraceEntry[] = createEmptyMcpTrace()
): NewsPipelineResponse {
  return {
    ok: false,
    query,
    lang,
    max,
    stages: createPipelineStages(),
    articles: [],
    summary: null,
    fileName: null,
    fileUrl: null,
    mcpTrace,
    error
  };
}

function getTextContent(result: ToolCallResult) {
  const content = Array.isArray((result as { content?: unknown }).content)
    ? ((result as { content: Array<{ type?: string; text?: string }> }).content)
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
      error: "Tool returned malformed JSON."
    };
  }
}

function getProviderErrorMessage(status: number, payload: unknown) {
  if (isRecord(payload)) {
    const candidates = [
      payload.error,
      payload.message,
      payload.errors,
      payload.detail,
      payload.title
    ];

    for (const candidate of candidates) {
      if (typeof candidate === "string" && candidate.trim()) {
        return candidate.trim();
      }
    }
  }

  return `Provider request failed with status ${status}.`;
}

function sanitizeFileBaseName(value: string) {
  const normalized = value.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  const cleaned = normalized
    .replace(/[^a-zA-Z0-9]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);

  return cleaned || "news-summary";
}

function createSafeMarkdownFileName(input: string) {
  const baseName = sanitizeFileBaseName(input);
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  const suffix = Math.random().toString(36).slice(2, 8);
  return `${baseName}-${timestamp}-${suffix}.md`;
}

function resolveResultFilePath(fileName: string) {
  if (!resultFileNamePattern.test(fileName) || basename(fileName) !== fileName) {
    return null;
  }

  const filePath = resolve(resultsDir, fileName);
  const normalizedResultsDir = `${resolve(resultsDir)}${process.platform === "win32" ? "\\" : "/"}`;

  if (!filePath.startsWith(normalizedResultsDir)) {
    return null;
  }

  return filePath;
}

export function getNewsPipelineResultFilePath(fileName: string) {
  return resolveResultFilePath(fileName);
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

function buildSummarizePrompt(query: string, articles: NewsArticle[], lang: NewsLanguage) {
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

async function summarizeNews(query: string, articles: NewsArticle[], lang: NewsLanguage) {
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

async function saveMarkdownToFile(markdown: string, fileNameInput?: string) {
  try {
    const fileName = createSafeMarkdownFileName(fileNameInput ?? "news-summary");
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

function createNewsPipelineServer() {
  const server = new McpServer({
    name: "news-pipeline",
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

  registerTool(
    "summarize",
    {
      description: "Summarize search results into Markdown using DeepSeek.",
      inputSchema: summarizeInputSchema
    },
    async (args: unknown) => {
      const input = summarizeInputSchema.parse(args);
      return summarizeNews(input.query, input.articles, input.lang);
    }
  );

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

export function createNewsPipelineMcpServer() {
  return createNewsPipelineServer();
}

export async function runNewsPipelineMcpServer() {
  const server = createNewsPipelineServer();
  await server.connect(new StdioServerTransport());
}

export async function withNewsPipelineMcpClient<T>(callback: (client: Client) => Promise<T>) {
  const env = Object.fromEntries(
    Object.entries(process.env).flatMap(([key, value]) => (typeof value === "string" ? [[key, value]] : []))
  );
  const transport = new StdioClientTransport({
    command: tsxBinary,
    args: [mcpServerEntry],
    env
  });
  const client = new Client({
    name: "news-pipeline-backend",
    version: "1.0.0"
  });

  await client.connect(transport);

  try {
    return await callback(client);
  } finally {
    await client.close().catch(() => undefined);
  }
}

export async function listNewsPipelineTools() {
  const startedAt = Date.now();

  try {
    return await withNewsPipelineMcpClient(async (client) => {
      const { result, trace } = await traceListTools(client);

      return {
        tools: result?.tools ?? [],
        mcpTrace: [trace]
      };
    });
  } catch (error) {
    const errorText = getTracePreviewFromError(error);
    return {
      tools: [],
      mcpTrace: [
        createMcpTraceEntry({
          operation: "listTools",
          toolName: null,
          status: "error",
          durationMs: Date.now() - startedAt,
          inputSummary: "Discover available MCP tools from the news-pipeline server.",
          outputSummary: errorText,
          isError: true,
          preview: errorText
        })
      ]
    };
  }
}

export async function runNewsPipeline(query: string, lang: NewsLanguage, max: number): Promise<NewsPipelineResponse> {
  return withNewsPipelineMcpClient(async (client) => {
    const stages: NewsPipelineStage[] = createPipelineStages();
    const mcpTrace: McpTraceEntry[] = [];

    const fail = (stageIndex: number, detail: string): NewsPipelineResponse => {
      stages[stageIndex] = {
        ...stages[stageIndex],
        status: "error",
        detail
      };

      return {
        ok: false,
        query,
        lang,
        max,
        stages,
        articles: [],
        summary: null,
        fileName: null,
        fileUrl: null,
        mcpTrace,
        error: detail
      };
    };

    stages[0].status = "running";
    const searchAttempt = await traceCallTool(client, "search", {
      query,
      lang,
      max
    });
    mcpTrace.push(searchAttempt.trace);
    const searchResult = searchAttempt.result;

    if (!searchResult || searchResult.isError) {
      const searchError = searchResult ? getTextContent(searchResult) : "";
      return fail(0, searchError || "GNews search failed.");
    }

    const searchPayloadText = getTextContent(searchResult);
    if (!searchPayloadText.trim()) {
      return fail(0, "GNews search returned an empty payload.");
    }

    const searchParsed = parseJsonText(searchPayloadText);
    if (searchParsed.error || !isRecord(searchParsed.value) || !Array.isArray(searchParsed.value.articles)) {
      return fail(0, searchParsed.error || "GNews search returned an unexpected payload.");
    }

    const searchPayload = searchParsed.value as SearchToolResult;
    const articles = searchPayload.articles;

    if (articles.length === 0) {
      return fail(0, "GNews returned no articles.");
    }

    stages[0] = {
      ...stages[0],
      status: "done",
      detail: `${articles.length} articles`
    };
    stages[1].status = "running";

    const summarizeAttempt = await traceCallTool(client, "summarize", {
      query,
      articles,
      lang
    });
    mcpTrace.push(summarizeAttempt.trace);
    const summarizeResult = summarizeAttempt.result;

    if (!summarizeResult || summarizeResult.isError) {
      const summarizeError = summarizeResult ? getTextContent(summarizeResult) : "";
      return fail(1, summarizeError || "DeepSeek summarization failed.");
    }

    const summary = getTextContent(summarizeResult).trim();
    stages[1] = {
      ...stages[1],
      status: "done",
      detail: `${summary.length} chars`
    };
    stages[2].status = "running";

    const saveAttempt = await traceCallTool(client, "saveToFile", {
      markdown: summary,
      fileName: query
    });
    mcpTrace.push(saveAttempt.trace);
    const saveResult = saveAttempt.result;

    if (!saveResult || saveResult.isError) {
      const saveError = saveResult ? getTextContent(saveResult) : "";
      return fail(2, saveError || "Saving the summary failed.");
    }

    const savePayloadText = getTextContent(saveResult);
    if (!savePayloadText.trim()) {
      return fail(2, "saveToFile returned an empty payload.");
    }

    const saveParsed = parseJsonText(savePayloadText);
    if (
      saveParsed.error ||
      !isRecord(saveParsed.value) ||
      typeof saveParsed.value.fileName !== "string" ||
      typeof saveParsed.value.fileUrl !== "string"
    ) {
      return fail(2, saveParsed.error || "saveToFile returned an unexpected payload.");
    }

    const savePayload = saveParsed.value as SaveToFileToolResult;
    stages[2] = {
      ...stages[2],
      status: "done",
      detail: savePayload.fileName
    };

    return {
      ok: true,
      query,
      lang,
      max,
      stages,
      articles,
      summary,
      fileName: savePayload.fileName,
      fileUrl: savePayload.fileUrl,
      mcpTrace
    };
  });
}
