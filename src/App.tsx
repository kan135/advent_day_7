import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  Languages,
  LoaderCircle,
  Paperclip,
  Play,
  Search,
  Send,
  Trash2,
  X
} from "lucide-react";
import { ChangeEvent, FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";

type UiAttachment = {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  text: string;
};

type ResponseMeta = {
  latencyMs: number;
  promptTokens: number | null;
  completionTokens: number | null;
  totalTokens: number | null;
  contextTokens: number | null;
  contextWindowTokens: number | null;
  model: string;
};

type UiMessage = {
  id: string;
  role: Role;
  content: string;
  attachments?: UiAttachment[];
  inputTokens?: number | null;
  meta?: ResponseMeta;
};

type HealthResponse = {
  model: string;
  configured: boolean;
  contextWindowTokens: number | null;
  gnewsDefaultLang?: "ru" | "en";
};

type McpToolInfo = {
  name: string;
  description?: string;
};

type OrchestrationServerName = "news-server" | "analysis-server" | "files-server";
type OrchestrationPhase = "discover" | "decide" | "call";
type OrchestrationToolName = "listTools" | "search" | "rankArticles" | "summarize" | "saveToFile";

type McpTraceEntry = {
  id: string;
  operation: "listTools" | "callTool";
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

type OrchestrationRouteEntry = {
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
  deepSeekDialog?: DeepSeekDialog;
};

type DeepSeekDialogAttempt = {
  attempt: number;
  request: {
    model: string;
    messages: Array<{
      role: "system" | "user";
      content: string;
    }>;
    response_format?: {
      type?: string;
    };
    stream?: boolean;
    temperature?: number;
    thinking?: {
      type?: string;
    };
  };
  response: {
    attempt: number;
    rawContent: string;
    parsedJson?: unknown;
    parsedDecision?: {
      server?: OrchestrationServerName;
      toolName?: OrchestrationToolName;
      reason?: string;
    } | null;
    error?: string;
  };
  validation: {
    accepted: boolean;
    reason?: string;
    error?: string;
    selectedTarget?: {
      server: OrchestrationServerName;
      toolName: OrchestrationToolName;
    };
  };
};

type DeepSeekDialog = {
  attempts: DeepSeekDialogAttempt[];
};

type OrchestrationServerInfo = {
  name: OrchestrationServerName;
  transport: "stdio";
  entrypoint: string;
  tools: McpToolInfo[];
};

type OrchestrationStage = {
  name: "discover" | "search" | "rankArticles" | "summarize" | "saveToFile";
  status: "pending" | "running" | "done" | "error";
  detail?: string;
};

type RankedArticle = NewsPipelineResponse["articles"][number] & {
  score: number;
  matchedTerms: string[];
  position: number;
  reason: string;
};

type McpToolsResponse = {
  tools: McpToolInfo[];
  mcpTrace?: McpTraceEntry[];
};

type OrchestrationToolsResponse = {
  servers: OrchestrationServerInfo[];
  routeTimeline: OrchestrationRouteEntry[];
};

type NewsLanguage = "ru" | "en";

type NewsPipelineStage = {
  name: "search" | "summarize" | "saveToFile";
  status: "pending" | "running" | "done" | "error";
  detail?: string;
};

type NewsPipelineResponse = {
  ok: boolean;
  query: string;
  lang: NewsLanguage;
  max: number;
  stages: NewsPipelineStage[];
  articles: Array<{
    title: string;
    description: string | null;
    content: string | null;
    url: string;
    image: string | null;
    publishedAt: string;
    source: {
      name: string;
      url: string | null;
    };
  }>;
  summary: string | null;
  fileName: string | null;
  fileUrl: string | null;
  mcpTrace?: McpTraceEntry[];
  error?: string;
};

type OrchestrationResearchReportResponse = {
  ok: boolean;
  query: string;
  lang: NewsLanguage;
  max: number;
  stages: OrchestrationStage[];
  servers: OrchestrationServerInfo[];
  routeTimeline: OrchestrationRouteEntry[];
  articles: NewsPipelineResponse["articles"];
  rankedArticles: RankedArticle[];
  summary: string | null;
  fileName: string | null;
  fileUrl: string | null;
  error?: string;
};

type StoredChatState = {
  messages: UiMessage[];
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt?: string;
};

const LEGACY_STORAGE_KEY = "deepseek-telegram-chat:messages";
const USER_ID_STORAGE_KEY = "deepseek-telegram-chat:user-id";
const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const ALLOWED_ATTACHMENT_EXTENSIONS = new Set([
  "txt",
  "md",
  "markdown",
  "json",
  "csv",
  "log",
  "ts",
  "tsx",
  "js",
  "jsx",
  "css",
  "html",
  "xml",
  "yaml",
  "yml",
  "sql",
  "py",
  "java",
  "kt",
  "go",
  "rs",
  "sh"
]);
const ATTACHMENT_ACCEPT = [
  ".txt",
  ".md",
  ".markdown",
  ".json",
  ".csv",
  ".log",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".css",
  ".html",
  ".xml",
  ".yaml",
  ".yml",
  ".sql",
  ".py",
  ".java",
  ".kt",
  ".go",
  ".rs",
  ".sh"
].join(",");

function createId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function createUserId() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID().replace(/-/g, "_");
  }

  return createId().replace(/-/g, "_");
}

function getOrCreateUserId() {
  const stored = localStorage.getItem(USER_ID_STORAGE_KEY);

  if (stored) {
    return stored;
  }

  const next = createUserId();
  localStorage.setItem(USER_ID_STORAGE_KEY, next);
  return next;
}

function isUiMessage(message: unknown): message is UiMessage {
  if (!message || typeof message !== "object") {
    return false;
  }

  const candidate = message as Partial<UiMessage>;
  return (
    typeof candidate.id === "string" &&
    (candidate.role === "user" || candidate.role === "assistant") &&
    typeof candidate.content === "string"
  );
}

function isSupportedAttachmentName(name: string) {
  const dotIndex = name.lastIndexOf(".");

  if (dotIndex < 0 || dotIndex === name.length - 1) {
    return false;
  }

  return ALLOWED_ATTACHMENT_EXTENSIONS.has(name.slice(dotIndex + 1).toLowerCase());
}

function formatAttachmentSize(size: number) {
  if (size < 1024) {
    return `${size} B`;
  }

  return `${(size / 1024).toFixed(size >= 10 * 1024 ? 0 : 1)} KiB`;
}

function inferAttachmentMimeType(file: File) {
  return file.type.trim() || "text/plain";
}

function deriveContextTokensInfo(messages: UiMessage[]) {
  let contextTokens = 0;
  let contextTokensExact = true;
  let hasAssistantMessages = false;
  let hasUsableContextTokens = false;

  for (const message of messages) {
    if (message.role !== "assistant") {
      continue;
    }

    hasAssistantMessages = true;
    const value = message.meta?.contextTokens ?? message.meta?.totalTokens;

    if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
      contextTokens = value;
      hasUsableContextTokens = true;
    } else {
      contextTokensExact = false;
    }
  }

  if (hasAssistantMessages && !hasUsableContextTokens) {
    contextTokensExact = false;
  }

  return {
    contextTokens,
    contextTokensExact
  };
}

function deriveConversationTokens(messages: UiMessage[]) {
  let hasIncompleteAssistantMeta = false;
  let conversationTokens = 0;

  for (const message of messages) {
    if (message.role !== "assistant") {
      continue;
    }

    if (typeof message.meta?.totalTokens === "number") {
      conversationTokens += message.meta.totalTokens;
    } else {
      hasIncompleteAssistantMeta = true;
    }
  }

  return {
    conversationTokens,
    conversationTokensExact: !hasIncompleteAssistantMeta
  };
}

function loadLegacyStoredState(): StoredChatState | null {
  try {
    const raw = localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) {
      return null;
    }

    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      const stored = parsed as Partial<StoredChatState>;
      const messages = Array.isArray(stored.messages) ? stored.messages.filter(isUiMessage) : [];
      const derivedContextTokens = deriveContextTokensInfo(messages);
      const contextTokens =
        typeof stored.contextTokens === "number" && Number.isFinite(stored.contextTokens)
          ? stored.contextTokens
          : derivedContextTokens.contextTokens;
      const conversationTokensInfo = deriveConversationTokens(messages);
      const contextWindowTokens =
        typeof stored.contextWindowTokens === "number" && Number.isFinite(stored.contextWindowTokens)
          ? stored.contextWindowTokens
          : DEFAULT_CONTEXT_WINDOW_TOKENS;

      return {
        messages,
        contextTokens: Math.max(0, contextTokens),
        contextTokensExact:
          typeof stored.contextTokensExact === "boolean"
            ? stored.contextTokensExact
            : derivedContextTokens.contextTokensExact,
        conversationTokens: conversationTokensInfo.conversationTokens,
        conversationTokensExact: conversationTokensInfo.conversationTokensExact,
        contextWindowTokens
      };
    }

    const messages = parsed.filter(isUiMessage);
    const derivedContextTokens = deriveContextTokensInfo(messages);
    const conversationTokensInfo = deriveConversationTokens(messages);

    return {
      messages,
      contextTokens: derivedContextTokens.contextTokens,
      contextTokensExact: derivedContextTokens.contextTokensExact,
      conversationTokens: conversationTokensInfo.conversationTokens,
      conversationTokensExact: conversationTokensInfo.conversationTokensExact,
      contextWindowTokens: DEFAULT_CONTEXT_WINDOW_TOKENS
    };
  } catch {
    return null;
  }
}

function formatLatency(ms: number) {
  if (ms < 1000) {
    return `${ms}ms`;
  }

  return `${(ms / 1000).toFixed(1)}s`;
}

function formatNumber(value: number | null) {
  if (value === null) {
    return "н/д";
  }

  return new Intl.NumberFormat("ru-RU").format(value);
}

function formatUserMeta(inputTokens: number | null | undefined) {
  if (typeof inputTokens === "number") {
    return `сообщение ~${formatNumber(inputTokens)} ток`;
  }

  return "сообщение: н/д";
}

function formatAssistantMeta(meta: ResponseMeta) {
  return `${formatLatency(meta.latencyMs)} · вход контекста ${formatNumber(
    meta.promptTokens
  )} ток · ответ ${formatNumber(meta.completionTokens)} ток · всего ${formatNumber(meta.totalTokens)} ток`;
}

async function requestJson<T>(input: RequestInfo | URL, init: RequestInit, fallbackError: string) {
  const response = await fetch(input, init);
  const rawBody = await response.text();
  let data: unknown = null;

  if (rawBody.trim()) {
    try {
      data = JSON.parse(rawBody);
    } catch {
      throw new Error(
        response.ok
          ? "Сервер вернул некорректный JSON."
          : `${fallbackError} Проверьте, что backend запущен.`
      );
    }
  }

  if (!response.ok) {
    const errorMessage =
      data && typeof data === "object" && "error" in data && typeof data.error === "string"
        ? data.error
        : fallbackError;

    throw new Error(errorMessage);
  }

  if (data === null) {
    throw new Error(`${fallbackError} Сервер вернул пустой ответ.`);
  }

  return data as T;
}

async function requestPipelineJson(input: RequestInfo | URL, init: RequestInit, fallbackError: string) {
  const response = await fetch(input, init);
  const rawBody = await response.text();

  if (!rawBody.trim()) {
    throw new Error(
      response.ok
        ? "Сервер вернул пустой ответ."
        : `${fallbackError} Проверьте, что backend запущен.`
    );
  }

  let data: unknown;
  try {
    data = JSON.parse(rawBody);
  } catch {
    throw new Error(
      response.ok
        ? "Сервер вернул некорректный JSON."
        : `${fallbackError} Проверьте, что backend запущен.`
    );
  }

  return {
    ok: response.ok,
    status: response.status,
    data
  };
}

function isNewsLanguage(value: unknown): value is NewsLanguage {
  return value === "ru" || value === "en";
}

function normalizeNewsArticle(value: unknown) {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<NewsPipelineResponse["articles"][number]>;
  const source = candidate.source;

  if (
    typeof candidate.title !== "string" ||
    typeof candidate.url !== "string" ||
    typeof candidate.publishedAt !== "string" ||
    !source ||
    typeof source !== "object" ||
    typeof source.name !== "string"
  ) {
    return null;
  }

  return {
    title: candidate.title,
    description: typeof candidate.description === "string" ? candidate.description : null,
    content: typeof candidate.content === "string" ? candidate.content : null,
    url: candidate.url,
    image: typeof candidate.image === "string" ? candidate.image : null,
    publishedAt: candidate.publishedAt,
    source: {
      name: source.name,
      url: typeof source.url === "string" ? source.url : null
    }
  };
}

function normalizeRankedArticle(value: unknown): RankedArticle | null {
  const article = normalizeNewsArticle(value);
  if (!article || !value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<RankedArticle>;
  if (
    typeof candidate.score !== "number" ||
    !Array.isArray(candidate.matchedTerms) ||
    typeof candidate.position !== "number" ||
    typeof candidate.reason !== "string"
  ) {
    return null;
  }

  return {
    ...article,
    score: candidate.score,
    matchedTerms: candidate.matchedTerms.filter((term): term is string => typeof term === "string"),
    position: candidate.position,
    reason: candidate.reason
  };
}

function normalizeNewsPipelineStage(value: unknown): NewsPipelineStage | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<NewsPipelineStage>;
  if (
    candidate.name !== "search" &&
    candidate.name !== "summarize" &&
    candidate.name !== "saveToFile"
  ) {
    return null;
  }

  if (
    candidate.status !== "pending" &&
    candidate.status !== "running" &&
    candidate.status !== "done" &&
    candidate.status !== "error"
  ) {
    return null;
  }

  return {
    name: candidate.name,
    status: candidate.status,
    detail: typeof candidate.detail === "string" ? candidate.detail : undefined
  };
}

function normalizeMcpTraceEntry(value: unknown): McpTraceEntry | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<McpTraceEntry>;

  if (candidate.operation !== "listTools" && candidate.operation !== "callTool") {
    return null;
  }

  if (
    candidate.toolName !== "search" &&
    candidate.toolName !== "summarize" &&
    candidate.toolName !== "saveToFile" &&
    candidate.toolName !== null
  ) {
    return null;
  }

  if (candidate.server !== "news-pipeline" || candidate.transport !== "stdio") {
    return null;
  }

  if (candidate.status !== "done" && candidate.status !== "error") {
    return null;
  }

  return {
    id: typeof candidate.id === "string" ? candidate.id : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    operation: candidate.operation,
    toolName: candidate.toolName,
    server: candidate.server,
    transport: candidate.transport,
    status: candidate.status,
    durationMs:
      typeof candidate.durationMs === "number" && Number.isFinite(candidate.durationMs)
        ? candidate.durationMs
        : 0,
    inputSummary: typeof candidate.inputSummary === "string" ? candidate.inputSummary : "",
    outputSummary: typeof candidate.outputSummary === "string" ? candidate.outputSummary : "",
    isError: candidate.isError === true,
    preview: typeof candidate.preview === "string" ? candidate.preview : ""
  };
}

function normalizeMcpTraceList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((entry) => {
    const normalized = normalizeMcpTraceEntry(entry);
    return normalized ? [normalized] : [];
  });
}

function normalizeMcpToolInfo(value: unknown): McpToolInfo | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<McpToolInfo>;
  if (typeof candidate.name !== "string" || !candidate.name.trim()) {
    return null;
  }

  return {
    name: candidate.name,
    description: typeof candidate.description === "string" ? candidate.description : undefined
  };
}

function normalizeMcpToolInfoList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((entry) => {
    const normalized = normalizeMcpToolInfo(entry);
    return normalized ? [normalized] : [];
  });
}

function normalizeOrchestrationRouteEntry(value: unknown): OrchestrationRouteEntry | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<OrchestrationRouteEntry>;
  if (candidate.phase !== "discover" && candidate.phase !== "decide" && candidate.phase !== "call") {
    return null;
  }

  if (
    candidate.server !== "news-server" &&
    candidate.server !== "analysis-server" &&
    candidate.server !== "files-server"
  ) {
    return null;
  }

  if (
    candidate.toolName !== "listTools" &&
    candidate.toolName !== "search" &&
    candidate.toolName !== "rankArticles" &&
    candidate.toolName !== "summarize" &&
    candidate.toolName !== "saveToFile"
  ) {
    return null;
  }

  if (candidate.status !== "done" && candidate.status !== "error") {
    return null;
  }

  return {
    id: typeof candidate.id === "string" ? candidate.id : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    order: typeof candidate.order === "number" && Number.isFinite(candidate.order) ? candidate.order : 0,
    phase: candidate.phase,
    server: candidate.server,
    toolName: candidate.toolName,
    reason: typeof candidate.reason === "string" ? candidate.reason : "",
    status: candidate.status,
    durationMs:
      typeof candidate.durationMs === "number" && Number.isFinite(candidate.durationMs)
        ? candidate.durationMs
        : 0,
    inputSummary: typeof candidate.inputSummary === "string" ? candidate.inputSummary : "",
    outputSummary: typeof candidate.outputSummary === "string" ? candidate.outputSummary : "",
    isError: candidate.isError === true,
    preview: typeof candidate.preview === "string" ? candidate.preview : "",
    deepSeekDialog: normalizeDeepSeekDialog(candidate.deepSeekDialog)
  };
}

function normalizeDeepSeekDialog(value: unknown): DeepSeekDialog | undefined {
  if (!value || typeof value !== "object") {
    return undefined;
  }

  const candidate = value as Partial<DeepSeekDialog> & {
    attempts?: unknown;
  };

  if (!Array.isArray(candidate.attempts)) {
    return undefined;
  }

  const attempts = candidate.attempts.flatMap((attempt) => {
    if (!attempt || typeof attempt !== "object") {
      return [];
    }

    const candidateAttempt = attempt as Partial<DeepSeekDialogAttempt> & {
      request?: unknown;
      response?: unknown;
      validation?: unknown;
    };

    const request = candidateAttempt.request;
    const response = candidateAttempt.response;
    const validation = candidateAttempt.validation;

    if (
      typeof candidateAttempt.attempt !== "number" ||
      !Number.isFinite(candidateAttempt.attempt) ||
      !request ||
      typeof request !== "object" ||
      !response ||
      typeof response !== "object" ||
      !validation ||
      typeof validation !== "object"
    ) {
      return [];
    }

    const candidateRequest = request as DeepSeekDialogAttempt["request"] & {
      messages?: unknown;
    };
    const candidateResponse = response as DeepSeekDialogAttempt["response"];
    const candidateValidation = validation as DeepSeekDialogAttempt["validation"];

    if (!Array.isArray(candidateRequest.messages)) {
      return [];
    }

    return [
      {
        attempt: candidateAttempt.attempt,
        request: {
          model: typeof candidateRequest.model === "string" ? candidateRequest.model : "",
          messages: candidateRequest.messages.flatMap((message) => {
            if (!message || typeof message !== "object") {
              return [];
            }

            const candidateMessage = message as {
              role?: unknown;
              content?: unknown;
            };

            if (
              (candidateMessage.role !== "system" && candidateMessage.role !== "user") ||
              typeof candidateMessage.content !== "string"
            ) {
              return [];
            }

            return [
              {
                role: candidateMessage.role as "system" | "user",
                content: candidateMessage.content
              }
            ];
          }),
          response_format:
            candidateRequest.response_format && typeof candidateRequest.response_format === "object"
              ? {
                  type:
                    typeof candidateRequest.response_format.type === "string"
                      ? candidateRequest.response_format.type
                      : undefined
                }
              : undefined,
          stream: typeof candidateRequest.stream === "boolean" ? candidateRequest.stream : undefined,
          temperature:
            typeof candidateRequest.temperature === "number" && Number.isFinite(candidateRequest.temperature)
              ? candidateRequest.temperature
              : undefined,
          thinking:
            candidateRequest.thinking && typeof candidateRequest.thinking === "object"
              ? {
                  type:
                    typeof candidateRequest.thinking.type === "string"
                      ? candidateRequest.thinking.type
                      : undefined
                }
              : undefined
        },
        response: {
          attempt:
            typeof candidateResponse.attempt === "number" && Number.isFinite(candidateResponse.attempt)
              ? candidateResponse.attempt
              : candidateAttempt.attempt,
          rawContent: typeof candidateResponse.rawContent === "string" ? candidateResponse.rawContent : "",
          parsedJson: candidateResponse.parsedJson,
          parsedDecision:
            candidateResponse.parsedDecision && typeof candidateResponse.parsedDecision === "object"
              ? {
                  server:
                    candidateResponse.parsedDecision.server === "news-server" ||
                    candidateResponse.parsedDecision.server === "analysis-server" ||
                    candidateResponse.parsedDecision.server === "files-server"
                      ? candidateResponse.parsedDecision.server
                      : undefined,
                  toolName:
                    candidateResponse.parsedDecision.toolName === "search" ||
                    candidateResponse.parsedDecision.toolName === "rankArticles" ||
                    candidateResponse.parsedDecision.toolName === "summarize" ||
                    candidateResponse.parsedDecision.toolName === "saveToFile"
                      ? candidateResponse.parsedDecision.toolName
                      : undefined,
                  reason: typeof candidateResponse.parsedDecision.reason === "string"
                    ? candidateResponse.parsedDecision.reason
                    : undefined
                }
              : candidateResponse.parsedDecision === null
                ? null
                : undefined,
          error: typeof candidateResponse.error === "string" ? candidateResponse.error : undefined
        },
        validation: {
          accepted: candidateValidation.accepted === true,
          reason: typeof candidateValidation.reason === "string" ? candidateValidation.reason : undefined,
          error: typeof candidateValidation.error === "string" ? candidateValidation.error : undefined,
          selectedTarget:
            candidateValidation.selectedTarget &&
            typeof candidateValidation.selectedTarget === "object" &&
            (candidateValidation.selectedTarget.server === "news-server" ||
              candidateValidation.selectedTarget.server === "analysis-server" ||
              candidateValidation.selectedTarget.server === "files-server") &&
            (candidateValidation.selectedTarget.toolName === "search" ||
              candidateValidation.selectedTarget.toolName === "rankArticles" ||
              candidateValidation.selectedTarget.toolName === "summarize" ||
              candidateValidation.selectedTarget.toolName === "saveToFile")
              ? {
                  server: candidateValidation.selectedTarget.server,
                  toolName: candidateValidation.selectedTarget.toolName
                }
              : undefined
        }
      }
    ];
  });

  if (attempts.length === 0) {
    return undefined;
  }

  return { attempts };
}

function normalizeOrchestrationRouteList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((entry) => {
    const normalized = normalizeOrchestrationRouteEntry(entry);
    return normalized ? [normalized] : [];
  });
}

function normalizeOrchestrationServerInfo(value: unknown): OrchestrationServerInfo | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<OrchestrationServerInfo> & {
    tools?: unknown;
  };

  if (
    candidate.name !== "news-server" &&
    candidate.name !== "analysis-server" &&
    candidate.name !== "files-server"
  ) {
    return null;
  }

  if (candidate.transport !== "stdio" || typeof candidate.entrypoint !== "string") {
    return null;
  }

  return {
    name: candidate.name,
    transport: candidate.transport,
    entrypoint: candidate.entrypoint,
    tools: normalizeMcpToolInfoList(candidate.tools)
  };
}

function normalizeOrchestrationServerList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((entry) => {
    const normalized = normalizeOrchestrationServerInfo(entry);
    return normalized ? [normalized] : [];
  });
}

function normalizeNewsPipelineResponse(
  payload: unknown,
  fallback: {
    query: string;
    lang: NewsLanguage;
    max: number;
    error: string;
  }
): NewsPipelineResponse {
  if (!payload || typeof payload !== "object") {
    return createFailedNewsPipelineResponse(fallback.query, fallback.lang, fallback.max, fallback.error);
  }

  const candidate = payload as Partial<NewsPipelineResponse> & {
    stages?: unknown;
    articles?: unknown;
    mcpTrace?: unknown;
  };

  if (
    typeof candidate.ok !== "boolean" ||
    typeof candidate.query !== "string" ||
    !isNewsLanguage(candidate.lang) ||
    typeof candidate.max !== "number" ||
    !Array.isArray(candidate.stages) ||
    !Array.isArray(candidate.articles)
  ) {
    const fallbackError =
      typeof candidate.error === "string" && candidate.error.trim() ? candidate.error : fallback.error;
    return createFailedNewsPipelineResponse(fallback.query, fallback.lang, fallback.max, fallbackError);
  }

  const stages = candidate.stages.flatMap((stage) => {
    const normalized = normalizeNewsPipelineStage(stage);
    return normalized ? [normalized] : [];
  });

  const articles = candidate.articles.flatMap((article) => {
    const normalized = normalizeNewsArticle(article);
    return normalized ? [normalized] : [];
  });

  return {
    ok: candidate.ok,
    query: candidate.query,
    lang: candidate.lang,
    max: candidate.max,
    stages: stages.length > 0 ? stages : [
      { name: "search", status: "pending" },
      { name: "summarize", status: "pending" },
      { name: "saveToFile", status: "pending" }
    ],
    articles,
    summary: typeof candidate.summary === "string" ? candidate.summary : null,
    fileName: typeof candidate.fileName === "string" ? candidate.fileName : null,
    fileUrl: typeof candidate.fileUrl === "string" ? candidate.fileUrl : null,
    mcpTrace: normalizeMcpTraceList(candidate.mcpTrace),
    error: typeof candidate.error === "string" ? candidate.error : undefined
  };
}

function normalizeOrchestrationResearchReportResponse(
  payload: unknown,
  fallback: {
    query: string;
    lang: NewsLanguage;
    max: number;
    error: string;
  }
): OrchestrationResearchReportResponse {
  if (!payload || typeof payload !== "object") {
    return {
      ok: false,
      query: fallback.query,
      lang: fallback.lang,
      max: fallback.max,
      stages: [
        { name: "discover", status: "pending" },
        { name: "search", status: "pending" },
        { name: "rankArticles", status: "pending" },
        { name: "summarize", status: "pending" },
        { name: "saveToFile", status: "pending" }
      ],
      servers: [],
      routeTimeline: [],
      articles: [],
      rankedArticles: [],
      summary: null,
      fileName: null,
      fileUrl: null,
      error: fallback.error
    };
  }

  const candidate = payload as Partial<OrchestrationResearchReportResponse> & {
    stages?: unknown;
    servers?: unknown;
    routeTimeline?: unknown;
    articles?: unknown;
    rankedArticles?: unknown;
  };

  if (
    typeof candidate.ok !== "boolean" ||
    typeof candidate.query !== "string" ||
    !isNewsLanguage(candidate.lang) ||
    typeof candidate.max !== "number" ||
    !Array.isArray(candidate.stages) ||
    !Array.isArray(candidate.servers) ||
    !Array.isArray(candidate.routeTimeline) ||
    !Array.isArray(candidate.articles) ||
    !Array.isArray(candidate.rankedArticles)
  ) {
    const fallbackError =
      typeof candidate.error === "string" && candidate.error.trim() ? candidate.error : fallback.error;
    return normalizeOrchestrationResearchReportResponse(
      null,
      {
        ...fallback,
        error: fallbackError
      }
    );
  }

  const stages = candidate.stages.flatMap((stage) => {
    if (!stage || typeof stage !== "object") {
      return [];
    }

    const candidateStage = stage as Partial<OrchestrationStage>;
    if (
      candidateStage.name !== "discover" &&
      candidateStage.name !== "search" &&
      candidateStage.name !== "rankArticles" &&
      candidateStage.name !== "summarize" &&
      candidateStage.name !== "saveToFile"
    ) {
      return [];
    }

    if (
      candidateStage.status !== "pending" &&
      candidateStage.status !== "running" &&
      candidateStage.status !== "done" &&
      candidateStage.status !== "error"
    ) {
      return [];
    }

    return [
      {
        name: candidateStage.name,
        status: candidateStage.status,
        detail: typeof candidateStage.detail === "string" ? candidateStage.detail : undefined
      }
    ];
  });

  return {
    ok: candidate.ok,
    query: candidate.query,
    lang: candidate.lang,
    max: candidate.max,
    stages: stages.length > 0
      ? stages
      : [
          { name: "discover", status: "pending" },
          { name: "search", status: "pending" },
          { name: "rankArticles", status: "pending" },
          { name: "summarize", status: "pending" },
          { name: "saveToFile", status: "pending" }
        ],
    servers: normalizeOrchestrationServerList(candidate.servers),
    routeTimeline: normalizeOrchestrationRouteList(candidate.routeTimeline),
    articles: candidate.articles.flatMap((article) => {
      const normalized = normalizeNewsArticle(article);
      return normalized ? [normalized] : [];
    }),
    rankedArticles: candidate.rankedArticles.flatMap((article) => {
      const normalized = normalizeRankedArticle(article);
      return normalized ? [normalized] : [];
    }),
    summary: typeof candidate.summary === "string" ? candidate.summary : null,
    fileName: typeof candidate.fileName === "string" ? candidate.fileName : null,
    fileUrl: typeof candidate.fileUrl === "string" ? candidate.fileUrl : null,
    error: typeof candidate.error === "string" ? candidate.error : undefined
  };
}

function createFailedNewsPipelineResponse(
  query: string,
  lang: NewsLanguage,
  max: number,
  error: string
): NewsPipelineResponse {
  return {
    ok: false,
    query,
    lang,
    max,
    stages: [
      { name: "search", status: "pending" },
      { name: "summarize", status: "pending" },
      { name: "saveToFile", status: "pending" }
    ],
    articles: [],
    summary: null,
    fileName: null,
    fileUrl: null,
    mcpTrace: [],
    error
  };
}

function formatPipelineStageStatus(status: NewsPipelineStage["status"]) {
  if (status === "running") {
    return "в работе";
  }

  if (status === "done") {
    return "готово";
  }

  if (status === "error") {
    return "ошибка";
  }

  return "ожидание";
}

function formatPipelineStageName(name: NewsPipelineStage["name"]) {
  if (name === "search") {
    return "Поиск";
  }

  if (name === "summarize") {
    return "Сводка";
  }

  return "Сохранение";
}

function getPipelineStageIcon(status: NewsPipelineStage["status"]) {
  if (status === "running") {
    return <LoaderCircle size={14} strokeWidth={2.1} className="is-spinning" />;
  }

  if (status === "done") {
    return <CheckCircle2 size={14} strokeWidth={2.1} />;
  }

  if (status === "error") {
    return <AlertTriangle size={14} strokeWidth={2.1} />;
  }

  return <span className="stage-dot" aria-hidden="true" />;
}

function formatMcpTraceOperation(operation: McpTraceEntry["operation"]) {
  if (operation === "listTools") {
    return "listTools";
  }

  return "callTool";
}

function formatMcpTraceToolName(toolName: McpTraceEntry["toolName"]) {
  if (toolName === null) {
    return "registry";
  }

  return toolName;
}

function getMcpTraceIcon(status: McpTraceEntry["status"]) {
  if (status === "done") {
    return <CheckCircle2 size={14} strokeWidth={2.1} />;
  }

  return <AlertTriangle size={14} strokeWidth={2.1} />;
}

function formatMcpTraceDuration(durationMs: number) {
  return `${Math.max(0, Math.round(durationMs))}ms`;
}

function formatMcpTraceLabel(trace: McpTraceEntry) {
  return `${formatMcpTraceOperation(trace.operation)} · ${formatMcpTraceToolName(trace.toolName)}`;
}

function formatMcpTraceSummary(trace: McpTraceEntry) {
  return `${trace.server} · ${trace.transport} · ${trace.isError ? "error" : "ok"}`;
}

function formatOrchestrationStageStatus(status: OrchestrationStage["status"]) {
  if (status === "running") {
    return "в работе";
  }

  if (status === "done") {
    return "готово";
  }

  if (status === "error") {
    return "ошибка";
  }

  return "ожидание";
}

function formatOrchestrationStageName(name: OrchestrationStage["name"]) {
  if (name === "discover") {
    return "Обнаружение";
  }

  if (name === "search") {
    return "Поиск";
  }

  if (name === "rankArticles") {
    return "Ранжирование";
  }

  if (name === "summarize") {
    return "Сводка";
  }

  return "Сохранение";
}

function formatOrchestrationPhase(phase: OrchestrationPhase) {
  if (phase === "discover") {
    return "обнаружение";
  }

  if (phase === "decide") {
    return "выбор";
  }

  return "вызов";
}

function formatOrchestrationToolName(toolName: OrchestrationToolName) {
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

function formatOrchestrationRouteStatus(status: OrchestrationRouteEntry["status"]) {
  return status === "done" ? "готово" : "ошибка";
}

function getOrchestrationRouteIcon(status: OrchestrationRouteEntry["status"]) {
  if (status === "done") {
    return <CheckCircle2 size={14} strokeWidth={2.1} />;
  }

  return <AlertTriangle size={14} strokeWidth={2.1} />;
}

function formatOrchestrationRouteSummary(entry: OrchestrationRouteEntry) {
  return `${entry.server} · ${formatOrchestrationPhase(entry.phase)} · ${entry.isError ? "ошибка" : "ок"}`;
}

function stringifyOrchestrationJson(value: unknown) {
  try {
    return JSON.stringify(value, null, 2) ?? "";
  } catch {
    return "";
  }
}

function renderDeepSeekDialog(dialog: DeepSeekDialog | undefined) {
  if (!dialog || dialog.attempts.length === 0) {
    return null;
  }

  return (
    <details className="mcp-route-dialog">
      <summary>Полный JSON</summary>
      <div className="mcp-route-dialog-body">
        {dialog.attempts.map((attempt) => (
          <div key={attempt.attempt} className="mcp-route-dialog-attempt">
            <div className="mcp-route-dialog-attempt-title">Попытка {attempt.attempt}</div>

            <section className="mcp-route-dialog-section">
              <div className="mcp-route-dialog-section-title">Запрос backend -&gt; DeepSeek</div>
              <pre>{stringifyOrchestrationJson(attempt.request)}</pre>
            </section>

            <section className="mcp-route-dialog-section">
              <div className="mcp-route-dialog-section-title">Ответ DeepSeek -&gt; backend</div>
              <pre>{stringifyOrchestrationJson(attempt.response)}</pre>
            </section>

            <section className="mcp-route-dialog-section">
              <div className="mcp-route-dialog-section-title">Валидация backend</div>
              <pre>{stringifyOrchestrationJson(attempt.validation)}</pre>
            </section>
          </div>
        ))}
      </div>
    </details>
  );
}

export default function App() {
  const [userId] = useState(getOrCreateUserId);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [contextTokens, setContextTokens] = useState(0);
  const [contextTokensExact, setContextTokensExact] = useState(true);
  const [conversationTokens, setConversationTokens] = useState(0);
  const [conversationTokensExact, setConversationTokensExact] = useState(true);
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [model, setModel] = useState("deepseek-v4-flash");
  const [gnewsDefaultLang, setGnewsDefaultLang] = useState<NewsLanguage>("ru");
  const [mcpToolNames, setMcpToolNames] = useState<string[]>([]);
  const [mcpToolTrace, setMcpToolTrace] = useState<McpTraceEntry[]>([]);
  const [isLoadingMcpTools, setIsLoadingMcpTools] = useState(true);
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [newsQuery, setNewsQuery] = useState("искусственный интеллект");
  const [newsLang, setNewsLang] = useState<NewsLanguage>("ru");
  const [newsMax, setNewsMax] = useState(5);
  const [newsPipeline, setNewsPipeline] = useState<NewsPipelineResponse | null>(null);
  const [isRunningNewsPipeline, setIsRunningNewsPipeline] = useState(false);
  const [newsPipelineError, setNewsPipelineError] = useState<string | null>(null);
  const [orchestrationServers, setOrchestrationServers] = useState<OrchestrationServerInfo[]>([]);
  const [orchestrationRouteTimeline, setOrchestrationRouteTimeline] = useState<OrchestrationRouteEntry[]>([]);
  const [isLoadingOrchestrationTools, setIsLoadingOrchestrationTools] = useState(true);
  const [orchestrationReport, setOrchestrationReport] = useState<OrchestrationResearchReportResponse | null>(null);
  const [isRunningOrchestration, setIsRunningOrchestration] = useState(false);
  const [orchestrationError, setOrchestrationError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const attachmentInputRef = useRef<HTMLInputElement | null>(null);
  const attachmentSelectionIdRef = useRef(0);

  const hasMessages = messages.length > 0;
  const isBusy = isSending || isLoadingHistory;

  function applyChatState(state: StoredChatState) {
    setMessages(state.messages);
    setContextTokens(state.contextTokens);
    setContextTokensExact(state.contextTokensExact);
    setConversationTokens(state.conversationTokens);
    setConversationTokensExact(state.conversationTokensExact);
    setContextWindowTokens(state.contextWindowTokens);
  }

  useEffect(() => {
    async function loadHealth() {
      try {
        const health = await requestJson<HealthResponse>(
          "/api/health",
          {},
          "Не удалось проверить состояние backend."
        );
        setModel(health.model);
        setContextWindowTokens(health.contextWindowTokens);
        if (health.gnewsDefaultLang === "ru" || health.gnewsDefaultLang === "en") {
          setGnewsDefaultLang(health.gnewsDefaultLang);
          setNewsLang(health.gnewsDefaultLang);
        }
      } catch {
        // Keep the local fallback when the dev API is temporarily unavailable.
      }
    }

    void loadHealth();
  }, []);

  useEffect(() => {
    let isCurrent = true;

    async function loadMcpTools() {
      setIsLoadingMcpTools(true);

      try {
        const tools = await requestJson<McpToolsResponse>(
          "/api/mcp/tools",
          {},
          "Не удалось загрузить MCP tools."
        );

        if (isCurrent) {
          setMcpToolNames(tools.tools.map((tool) => tool.name));
          setMcpToolTrace(normalizeMcpTraceList(tools.mcpTrace));
        }
      } catch {
        if (isCurrent) {
          setMcpToolNames([]);
          setMcpToolTrace([]);
        }
      } finally {
        if (isCurrent) {
          setIsLoadingMcpTools(false);
        }
      }
    }

    void loadMcpTools();

    return () => {
      isCurrent = false;
    };
  }, []);

  useEffect(() => {
    let isCurrent = true;

    async function loadOrchestrationTools() {
      setIsLoadingOrchestrationTools(true);

      try {
        const tools = await requestJson<OrchestrationToolsResponse>(
          "/api/mcp/orchestration/tools",
          {},
          "Не удалось загрузить Orchestration MCP tools."
        );

        if (isCurrent) {
          setOrchestrationServers(tools.servers);
          setOrchestrationRouteTimeline(normalizeOrchestrationRouteList(tools.routeTimeline));
        }
      } catch {
        if (isCurrent) {
          setOrchestrationServers([]);
          setOrchestrationRouteTimeline([]);
        }
      } finally {
        if (isCurrent) {
          setIsLoadingOrchestrationTools(false);
        }
      }
    }

    void loadOrchestrationTools();

    return () => {
      isCurrent = false;
    };
  }, []);

  useEffect(() => {
    let isCurrent = true;

    async function loadHistory() {
      setIsLoadingHistory(true);
      setError(null);

      try {
        let chatState = await requestJson<StoredChatState>(
          `/api/history?userId=${encodeURIComponent(userId)}`,
          {},
          "Не удалось загрузить историю чата."
        );
        const legacyState = loadLegacyStoredState();

        if (chatState.messages.length === 0 && legacyState && legacyState.messages.length > 0) {
          chatState = await requestJson<StoredChatState>(
            "/api/history",
            {
              method: "PUT",
              headers: {
                "Content-Type": "application/json"
              },
              body: JSON.stringify({
                userId,
                state: legacyState
              })
            },
            "Не удалось перенести локальную историю."
          );
        }

        localStorage.removeItem(LEGACY_STORAGE_KEY);

        if (isCurrent) {
          applyChatState(chatState);
        }
      } catch (caughtError) {
        const message =
          caughtError instanceof Error ? caughtError.message : "Не удалось загрузить историю чата.";

        if (isCurrent) {
          setError(message);
        }
      } finally {
        if (isCurrent) {
          setIsLoadingHistory(false);
        }
      }
    }

    void loadHistory();

    return () => {
      isCurrent = false;
    };
  }, [userId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isSending, isLoadingHistory]);

  async function handleAttachmentChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0] ?? null;
    const requestId = attachmentSelectionIdRef.current + 1;
    attachmentSelectionIdRef.current = requestId;

    input.value = "";

    if (!file || isBusy) {
      return;
    }

    if (!isSupportedAttachmentName(file.name)) {
      setError("Поддерживается только один текстовый файл с разрешенным расширением.");
      return;
    }

    try {
      const text = await file.text();

      if (attachmentSelectionIdRef.current !== requestId) {
        return;
      }

      if (!text.length) {
        setError("Файл не должен быть пустым.");
        return;
      }

      setError(null);
      setSelectedAttachment({
        id: createId(),
        name: file.name,
        mimeType: inferAttachmentMimeType(file),
        size: file.size,
        text
      });
    } catch {
      setError("Не удалось прочитать выбранный файл.");
    }
  }

  function openAttachmentPicker() {
    if (isBusy) {
      return;
    }

    attachmentInputRef.current?.click();
  }

  function removeSelectedAttachment() {
    attachmentSelectionIdRef.current += 1;
    setSelectedAttachment(null);
    if (attachmentInputRef.current) {
      attachmentInputRef.current.value = "";
    }
  }

  async function sendMessage(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();

    const content = draft.trim();
    const attachment = selectedAttachment;

    if ((!content && !attachment) || isBusy) {
      return;
    }

    const userMessage: UiMessage = {
      id: createId(),
      role: "user",
      content,
      attachments: attachment ? [attachment] : undefined
    };

    setDraft("");
    setSelectedAttachment(null);
    setError(null);
    setMessages((current) => [...current, userMessage]);
    setIsSending(true);

    try {
      const chatState = await requestJson<StoredChatState>(
        "/api/chat",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            content,
            attachments: attachment ? [attachment] : []
          })
        },
        "Не удалось получить ответ DeepSeek."
      );
      const lastAssistantMessage = [...chatState.messages]
        .reverse()
        .find((message) => message.role === "assistant" && message.meta);

      applyChatState(chatState);

      if (lastAssistantMessage?.meta) {
        setModel(lastAssistantMessage.meta.model);
      }
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось получить ответ DeepSeek.";

      setError(message);
      setMessages((current) => current.filter((messageItem) => messageItem.id !== userMessage.id));
      setDraft(content);
      setSelectedAttachment(attachment);
      inputRef.current?.focus();
    } finally {
      setIsSending(false);
    }
  }

  async function runNewsPipeline(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();

    const query = newsQuery.trim();
    const normalizedMax = Number.isFinite(newsMax) ? Math.trunc(newsMax) : 5;
    const max = Math.max(1, Math.min(20, normalizedMax));

    if (!query || isRunningNewsPipeline) {
      return;
    }

    setNewsPipelineError(null);
    setNewsPipeline(null);
    setIsRunningNewsPipeline(true);

    try {
      const result = await requestPipelineJson(
        "/api/mcp/news-pipeline",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            query,
            lang: newsLang,
            max
          })
        },
        "Не удалось запустить MCP-пайплайн."
      );
      const normalized = normalizeNewsPipelineResponse(result.data, {
        query,
        lang: newsLang,
        max,
        error: `Пайплайн завершился с ошибкой (${result.status}).`
      });

      setNewsPipeline(normalized);

      if (!result.ok) {
        setNewsPipelineError(
          normalized.error ?? `Пайплайн завершился с ошибкой (${result.status}).`
        );
      }
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось запустить MCP-пайплайн.";
      setNewsPipeline(createFailedNewsPipelineResponse(query, newsLang, max, message));
      setNewsPipelineError(message);
    } finally {
      setIsRunningNewsPipeline(false);
    }
  }

  async function runOrchestrationResearchReport(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();

    const query = newsQuery.trim();
    const normalizedMax = Number.isFinite(newsMax) ? Math.trunc(newsMax) : 5;
    const max = Math.max(1, Math.min(20, normalizedMax));

    if (!query || isRunningOrchestration) {
      return;
    }

    setOrchestrationError(null);
    setOrchestrationReport(null);
    setIsRunningOrchestration(true);

    try {
      const result = await requestPipelineJson(
        "/api/mcp/orchestration/research-report",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            query,
            lang: newsLang,
            max
          })
        },
        "Не удалось запустить Orchestration MCP."
      );
      const normalized = normalizeOrchestrationResearchReportResponse(result.data, {
        query,
        lang: newsLang,
        max,
        error: `Orchestration MCP завершился с ошибкой (${result.status}).`
      });

      setOrchestrationReport(normalized);
      setOrchestrationServers(normalized.servers);
      setOrchestrationRouteTimeline(normalized.routeTimeline);

      if (!result.ok) {
        setOrchestrationError(
          normalized.error ?? `Orchestration MCP завершился с ошибкой (${result.status}).`
        );
      }
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось запустить Orchestration MCP.";
      setOrchestrationReport(
        normalizeOrchestrationResearchReportResponse(null, {
          query,
          lang: newsLang,
          max,
          error: message
        })
      );
      setOrchestrationError(message);
    } finally {
      setIsRunningOrchestration(false);
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  }

  async function clearMessages() {
    if (!hasMessages || isBusy) {
      return;
    }

    const confirmed = window.confirm("Очистить чат и сбросить контекст?");
    if (!confirmed) {
      return;
    }

    const previousState: StoredChatState = {
      messages,
      contextTokens,
      contextTokensExact,
      conversationTokens,
      conversationTokensExact,
      contextWindowTokens
    };

    setMessages([]);
    setContextTokens(0);
    setContextTokensExact(true);
    setConversationTokens(0);
    setConversationTokensExact(true);
    setError(null);

    try {
      const chatState = await requestJson<StoredChatState>(
        `/api/history?userId=${encodeURIComponent(userId)}`,
        {
          method: "DELETE"
        },
        "Не удалось очистить историю чата."
      );

      applyChatState(chatState);
      localStorage.removeItem(LEGACY_STORAGE_KEY);
      inputRef.current?.focus();
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось очистить историю чата.";

      applyChatState(previousState);
      setError(message);
    }
  }

  const contextPercent =
    contextWindowTokens && contextWindowTokens > 0
      ? Math.min(100, Math.round((contextTokens / contextWindowTokens) * 100))
      : null;

  const contextFillWidth = `${contextPercent ?? 0}%`;
  const contextLabel =
    contextPercent === null
      ? "лимит контекста: н/д"
      : `${contextPercent}% · ${formatNumber(contextTokens)}/${formatNumber(contextWindowTokens)}`;
  const pipelineStages = newsPipeline?.stages ?? [
    { name: "search", status: "pending" as const },
    { name: "summarize", status: "pending" as const },
    { name: "saveToFile", status: "pending" as const }
  ];
  const pipelineTrace = newsPipeline?.mcpTrace ?? [];
  const hasPipelineRun = newsPipeline !== null;
  const visibleMcpTrace = hasPipelineRun ? [...mcpToolTrace, ...pipelineTrace] : mcpToolTrace;
  const pipelineFileUrl = newsPipeline?.fileUrl ? newsPipeline.fileUrl : null;
  const toolSummary = isLoadingMcpTools
    ? "tools загружаются..."
    : mcpToolNames.length > 0
      ? mcpToolNames.join(" · ")
      : "tools не загружены";
  const orchestrationStages = orchestrationReport?.stages ?? [
    { name: "discover", status: "pending" as const },
    { name: "search", status: "pending" as const },
    { name: "rankArticles", status: "pending" as const },
    { name: "summarize", status: "pending" as const },
    { name: "saveToFile", status: "pending" as const }
  ];
  const orchestrationRouteEntries = orchestrationReport?.routeTimeline ?? orchestrationRouteTimeline;
  const orchestrationFileUrl = orchestrationReport?.fileUrl ? orchestrationReport.fileUrl : null;
  const orchestrationToolSummary = isLoadingOrchestrationTools
    ? "registry загружается..."
    : orchestrationServers.length > 0
      ? orchestrationServers
          .map((server) => `${server.name}:${server.tools.map((tool) => tool.name).join(",") || "none"}`)
          .join(" · ")
      : "registry не загружен";

  return (
    <main className="app-shell">
      <div className="workspace-shell">
        <section className="chat-panel" aria-label="DeepSeek chat">
        <header className="chat-header">
          <div className="chat-avatar" aria-hidden="true">
            D
          </div>
          <div className="chat-title">
            <h1>DeepSeek</h1>
            <span>{isLoadingHistory ? "загрузка истории..." : isSending ? "печатает..." : "API chat"}</span>
          </div>
          <button
            className="icon-button"
            type="button"
            onClick={clearMessages}
            disabled={!hasMessages || isBusy}
            aria-label="Очистить сообщения"
            title="Очистить сообщения"
          >
            <Trash2 size={19} strokeWidth={2.1} />
          </button>
        </header>

        <div className="message-list" aria-live="polite">
          {!hasMessages && !isLoadingHistory && (
            <div className="empty-state">
              <div className="empty-title">Новый чат</div>
              <div className="empty-copy">Спросите DeepSeek о чем угодно.</div>
            </div>
          )}

          {isLoadingHistory && (
            <div className="empty-state">
              <div className="empty-title">Загрузка истории</div>
              <div className="empty-copy">Поднимаем сохраненный диалог.</div>
            </div>
          )}

          {messages.map((message) => (
            <article key={message.id} className={`message-row ${message.role}`}>
              <div className="message-bubble">
                {message.content && <div className="message-text">{message.content}</div>}
                {message.attachments?.length ? (
                  <div className="message-attachments">
                    {message.attachments.map((attachment) => (
                      <div
                        key={attachment.id}
                        className="attachment-chip attachment-chip--message"
                        title={`${attachment.name} · ${formatAttachmentSize(attachment.size)}`}
                      >
                        <Paperclip size={14} strokeWidth={2.2} />
                        <span className="attachment-chip-name">{attachment.name}</span>
                        <span className="attachment-chip-size">{formatAttachmentSize(attachment.size)}</span>
                      </div>
                    ))}
                  </div>
                ) : null}
                {message.role === "user" && (
                  <div className="message-meta">{formatUserMeta(message.inputTokens)}</div>
                )}
                {message.role === "assistant" && message.meta && (
                  <div className="message-meta" title={`Модель: ${message.meta.model}`}>
                    {formatAssistantMeta(message.meta)}
                  </div>
                )}
              </div>
            </article>
          ))}

          {isSending && (
            <article className="message-row assistant">
              <div className="message-bubble typing-bubble" aria-label="DeepSeek отвечает">
                <span />
                <span />
                <span />
              </div>
            </article>
          )}

          <div ref={endRef} />
        </div>

        {error && (
          <div className="error-bar" role="alert">
            {error}
          </div>
        )}

        <div className="context-meter" aria-label="Заполнение контекста">
          <div className="context-meter-row">
            <span>Контекст</span>
            <span title={`Модель: ${model}`}>
              {contextTokensExact ? contextLabel : "точные токены: н/д"}
            </span>
          </div>
          <div className="context-meter-total">
            {conversationTokensExact
              ? `Потрачено в диалоге: ${formatNumber(conversationTokens)} ток`
              : `Потрачено в диалоге: ${formatNumber(conversationTokens)}+ ток`}
          </div>
          <div
            className="context-meter-track"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={contextWindowTokens ?? undefined}
            aria-valuenow={contextWindowTokens ? contextTokens : undefined}
          >
            <div className="context-meter-fill" style={{ width: contextFillWidth }} />
          </div>
        </div>

        <form className="composer" onSubmit={sendMessage}>
          {selectedAttachment && (
            <div
              className="attachment-chip attachment-chip--composer"
              title={`${selectedAttachment.name} · ${formatAttachmentSize(selectedAttachment.size)}`}
            >
              <Paperclip size={14} strokeWidth={2.2} />
              <span className="attachment-chip-name">{selectedAttachment.name}</span>
              <span className="attachment-chip-size">{formatAttachmentSize(selectedAttachment.size)}</span>
              <button
                className="attachment-chip-remove"
                type="button"
                onClick={removeSelectedAttachment}
                aria-label="Удалить вложение"
                title="Удалить вложение"
              >
                <X size={14} strokeWidth={2.5} />
              </button>
            </div>
          )}
          <div className="composer-row">
            <textarea
              ref={inputRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Сообщение"
              rows={1}
              disabled={isBusy}
              aria-label="Сообщение"
            />
            <button
              className="icon-button attachment-button"
              type="button"
              onClick={openAttachmentPicker}
              disabled={isBusy}
              aria-label="Прикрепить файл"
              title="Прикрепить файл"
              >
              <Paperclip size={19} strokeWidth={2.1} />
            </button>
            <button
              className="send-button"
              type="submit"
              disabled={(!draft.trim() && !selectedAttachment) || isBusy}
              aria-label="Отправить сообщение"
              title="Отправить сообщение"
            >
              <Send size={20} strokeWidth={2.3} />
            </button>
          </div>
          <input
            ref={attachmentInputRef}
            className="attachment-input"
            type="file"
            accept={ATTACHMENT_ACCEPT}
            onChange={handleAttachmentChange}
            disabled={isBusy}
            tabIndex={-1}
            aria-hidden="true"
          />
        </form>
        </section>

        <aside className="mcp-panel" aria-label="MCP workflows">
          <div className="mcp-header">
            <div className="mcp-title">
              <div className="mcp-eyebrow">MCP news pipeline</div>
              <h2>Новости и сводка</h2>
            </div>
            <div className="mcp-tools" title={toolSummary}>
              <Search size={14} strokeWidth={2.2} />
              <span>{toolSummary}</span>
            </div>
          </div>

          <form className="mcp-form" onSubmit={runNewsPipeline}>
            <label className="mcp-field">
              <span>Запрос</span>
              <input
                type="text"
                value={newsQuery}
                onChange={(event) => setNewsQuery(event.target.value)}
                placeholder="Например, OpenAI или ИИ"
                disabled={isRunningNewsPipeline}
              />
            </label>

            <div className="mcp-inline-row">
              <div className="mcp-field">
                <span>Язык</span>
                <div className="segmented-control" role="group" aria-label="Язык поиска">
                  <button
                    type="button"
                    className={`segmented-button ${newsLang === "ru" ? "is-active" : ""}`}
                    onClick={() => setNewsLang("ru")}
                    aria-pressed={newsLang === "ru"}
                    disabled={isRunningNewsPipeline}
                  >
                    RU
                  </button>
                  <button
                    type="button"
                    className={`segmented-button ${newsLang === "en" ? "is-active" : ""}`}
                    onClick={() => setNewsLang("en")}
                    aria-pressed={newsLang === "en"}
                    disabled={isRunningNewsPipeline}
                  >
                    EN
                  </button>
                </div>
              </div>

              <label className="mcp-field mcp-field--max">
                <span>Макс. статей</span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  step={1}
                  value={newsMax}
                  onChange={(event) => setNewsMax(Number(event.target.value))}
                  disabled={isRunningNewsPipeline}
                />
              </label>
            </div>

            <button className="run-button" type="submit" disabled={isRunningNewsPipeline || !newsQuery.trim()}>
              {isRunningNewsPipeline ? (
                <>
                  <LoaderCircle size={16} strokeWidth={2.2} className="is-spinning" />
                  Выполняю
                </>
              ) : (
                <>
                  <Play size={16} strokeWidth={2.2} />
                  Запустить
                </>
              )}
            </button>
          </form>

          {newsPipelineError && (
            <div className="mcp-error" role="alert">
              {newsPipelineError}
            </div>
          )}

          <section className="mcp-stage-list" aria-label="Статусы пайплайна">
            {pipelineStages.map((stage) => (
              <div key={stage.name} className={`mcp-stage ${stage.status}`}>
                <div className="mcp-stage-row">
                  <span className="mcp-stage-name">{formatPipelineStageName(stage.name)}</span>
                  <span className="mcp-stage-status">
                    {getPipelineStageIcon(stage.status)}
                    {formatPipelineStageStatus(stage.status)}
                  </span>
                </div>
                {stage.detail && <div className="mcp-stage-detail">{stage.detail}</div>}
              </div>
            ))}
          </section>

          <section className="mcp-trace" aria-label="MCP trace">
            <div className="mcp-section-title">
              <Search size={14} strokeWidth={2.2} />
              <span>MCP trace</span>
            </div>
            {visibleMcpTrace.length > 0 ? (
              <div className="mcp-trace-list">
                {visibleMcpTrace.map((trace) => (
                  <div
                    key={trace.id}
                    className={`mcp-trace-row ${trace.status}`}
                    title={`${trace.preview}\nInput: ${trace.inputSummary}\nOutput: ${trace.outputSummary}`}
                  >
                    <div className="mcp-trace-main">
                      <div className="mcp-trace-label-row">
                        <span className="mcp-trace-label">{formatMcpTraceLabel(trace)}</span>
                        <span className="mcp-trace-status">
                          {getMcpTraceIcon(trace.status)}
                          {trace.status}
                        </span>
                      </div>
                      <div className="mcp-trace-detail">{trace.preview || trace.outputSummary}</div>
                    </div>
                    <div className="mcp-trace-meta">
                      <span>{formatMcpTraceDuration(trace.durationMs)}</span>
                      <span>{trace.isError ? "isError" : "ok"}</span>
                      <span>{formatMcpTraceSummary(trace)}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="mcp-placeholder">
                {hasPipelineRun
                  ? "Trace не был возвращен backend."
                  : isLoadingMcpTools
                    ? "Trace появится после загрузки tools."
                    : "Trace появится после запуска пайплайна."}
              </div>
            )}
          </section>

          <section className="mcp-summary" aria-label="Предпросмотр сводки">
            <div className="mcp-section-title">
              <Languages size={14} strokeWidth={2.2} />
              <span>Markdown</span>
            </div>
            <div className="mcp-summary-preview">
              {newsPipeline?.summary ? (
                <pre>{newsPipeline.summary}</pre>
              ) : (
                <div className="mcp-placeholder">
                  Сводка появится здесь после запуска пайплайна.
                </div>
              )}
            </div>
          </section>

          <section className="mcp-results" aria-label="Результат сохранения">
            <div className="mcp-section-title">
              <ExternalLink size={14} strokeWidth={2.2} />
              <span>Сохранённый файл</span>
            </div>
            {newsPipeline?.fileName && pipelineFileUrl ? (
              <a className="mcp-file-link" href={pipelineFileUrl} target="_blank" rel="noreferrer">
                {newsPipeline.fileName}
              </a>
            ) : (
              <div className="mcp-placeholder">Пока файл не сохранён.</div>
            )}
            {newsPipeline?.articles.length ? (
              <div className="mcp-articles-meta">
                Статей: {newsPipeline.articles.length} · язык: {newsPipeline.lang.toUpperCase()}
              </div>
            ) : null}
          </section>

          <section className="mcp-orchestration" aria-label="Orchestration MCP">
            <div className="mcp-section-title">
              <Search size={14} strokeWidth={2.2} />
              <span>Orchestration MCP</span>
            </div>

            <div className="mcp-server-grid" aria-label="Registered MCP servers">
              {orchestrationServers.length > 0 ? (
                orchestrationServers.map((server) => (
                  <div key={server.name} className="mcp-server-row">
                    <div className="mcp-server-head">
                      <span className="mcp-server-name">{server.name}</span>
                      <span className="mcp-server-transport">{server.transport}</span>
                    </div>
                    <div className="mcp-server-tools">
                      {server.tools.length > 0 ? (
                        server.tools.map((tool) => (
                          <span key={`${server.name}-${tool.name}`} className="mcp-tool-chip" title={tool.description}>
                            {tool.name}
                          </span>
                        ))
                      ) : (
                        <span className="mcp-placeholder">tools не загружены</span>
                      )}
                    </div>
                  </div>
                ))
              ) : (
                <div className="mcp-placeholder">
                  {isLoadingOrchestrationTools
                    ? "Registry загружается..."
                    : "Registry пока недоступен."}
                </div>
              )}
            </div>

            <form className="mcp-orchestration-form" onSubmit={runOrchestrationResearchReport}>
              <div className="mcp-orchestration-context">
                <span className="mcp-orchestration-label">Current flow</span>
                <div className="mcp-orchestration-chips">
                  <span className="mcp-flow-chip" title="Запрос">
                    {newsQuery.trim() || "—"}
                  </span>
                  <span className="mcp-flow-chip" title="Язык">
                    {newsLang.toUpperCase()}
                  </span>
                  <span className="mcp-flow-chip" title="Макс. статей">
                    {newsMax}
                  </span>
                </div>
              </div>

              <button
                className="run-button"
                type="submit"
                disabled={isRunningOrchestration || !newsQuery.trim()}
              >
                {isRunningOrchestration ? (
                  <>
                    <LoaderCircle size={16} strokeWidth={2.2} className="is-spinning" />
                    Выполняю
                  </>
                ) : (
                  <>
                    <Play size={16} strokeWidth={2.2} />
                    Research report
                  </>
                )}
              </button>
            </form>

            {orchestrationError && (
              <div className="mcp-error" role="alert">
                {orchestrationError}
              </div>
            )}

            <section className="mcp-stage-list" aria-label="Orchestration stages">
              {orchestrationStages.map((stage) => (
                <div key={stage.name} className={`mcp-stage ${stage.status}`}>
                  <div className="mcp-stage-row">
                    <span className="mcp-stage-name">{formatOrchestrationStageName(stage.name)}</span>
                    <span className="mcp-stage-status">
                      {getPipelineStageIcon(stage.status)}
                      {formatOrchestrationStageStatus(stage.status)}
                    </span>
                  </div>
                  {stage.detail && <div className="mcp-stage-detail">{stage.detail}</div>}
                </div>
              ))}
            </section>

            <section className="mcp-trace mcp-trace--orchestration" aria-label="Маршрут выполнения">
              <div className="mcp-section-title">
                <Search size={14} strokeWidth={2.2} />
                <span>Маршрут выполнения</span>
              </div>
              {orchestrationRouteEntries.length > 0 ? (
                <div className="mcp-route-list">
                  {orchestrationRouteEntries.map((entry) => (
                    <div
                      key={entry.id}
                      className={`mcp-route-row ${entry.status}`}
                      title={`${entry.reason}\nВход: ${entry.inputSummary}\nВыход: ${entry.outputSummary}`}
                    >
                      <div className="mcp-route-main">
                        <div className="mcp-route-label-row">
                          <span className="mcp-route-order">#{entry.order}</span>
                          <span className="mcp-route-phase">{formatOrchestrationPhase(entry.phase)}</span>
                          <span className="mcp-route-server">{entry.server}</span>
                          <span className="mcp-route-tool">{formatOrchestrationToolName(entry.toolName)}</span>
                          <span className="mcp-route-status">
                            {getOrchestrationRouteIcon(entry.status)}
                            {formatOrchestrationRouteStatus(entry.status)}
                          </span>
                        </div>
                        <div className="mcp-route-reason">{entry.reason}</div>
                        <div className="mcp-route-detail">{entry.preview || entry.outputSummary}</div>
                        {renderDeepSeekDialog(entry.deepSeekDialog)}
                      </div>
                      <div className="mcp-route-meta">
                        <span>{formatMcpTraceDuration(entry.durationMs)}</span>
                        <span>{entry.isError ? "ошибка" : "ок"}</span>
                        <span>{formatOrchestrationRouteSummary(entry)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="mcp-placeholder">
                  {isLoadingOrchestrationTools
                    ? "Маршрут загрузится вместе с реестром серверов."
                    : "Маршрут появится после запуска отчета."}
                </div>
              )}
            </section>

            <section className="mcp-summary" aria-label="Research summary">
              <div className="mcp-section-title">
                <Languages size={14} strokeWidth={2.2} />
                <span>Research summary</span>
              </div>
              <div className="mcp-summary-preview">
                {orchestrationReport?.summary ? (
                  <pre>{orchestrationReport.summary}</pre>
                ) : (
                  <div className="mcp-placeholder">
                    Summary will appear after the research report runs.
                  </div>
                )}
              </div>
            </section>

            <section className="mcp-results" aria-label="Research report output">
              <div className="mcp-section-title">
                <ExternalLink size={14} strokeWidth={2.2} />
                <span>Saved report</span>
              </div>
              {orchestrationReport?.fileName && orchestrationFileUrl ? (
                <a className="mcp-file-link" href={orchestrationFileUrl} target="_blank" rel="noreferrer">
                  {orchestrationReport.fileName}
                </a>
              ) : (
                <div className="mcp-placeholder">Report has not been saved yet.</div>
              )}
              {orchestrationReport?.rankedArticles.length ? (
                <div className="mcp-articles-meta">
                  Articles: {orchestrationReport.articles.length} · ranked: {orchestrationReport.rankedArticles.length}
                </div>
              ) : null}
            </section>
          </section>
        </aside>
      </div>
    </main>
  );
}
