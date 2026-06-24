import cors from "cors";
import "dotenv/config";
import express from "express";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";
import {
  callGitHubRepoTool,
  formatGitHubRepoContextForCompletion,
  GitHubMcpError,
  GitHubRepoContext,
  parseGitHubRepoInput,
  listGitHubMcpTools
} from "./github-mcp.js";

type ChatRole = "user" | "assistant";

type Attachment = {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  text: string;
};

type ChatMessage = {
  role: ChatRole;
  content: string;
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

type StoredMessage = {
  id: string;
  role: ChatRole;
  content: string;
  attachments?: Attachment[];
  inputTokens?: number | null;
  meta?: ResponseMeta;
  githubContext?: GitHubRepoContext;
};

type UserChatState = {
  messages: StoredMessage[];
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt: string;
};

type ChatHistoryStore = {
  version: 1;
  users: Record<string, UserChatState>;
};

const MODEL_CONTEXT_WINDOWS: Record<string, number> = {
  "deepseek-v4-flash": 1_000_000,
  "deepseek-v4-pro": 1_000_000,
  "deepseek-chat": 1_000_000,
  "deepseek-reasoner": 1_000_000
};

const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const DEFAULT_REQUEST_BODY_LIMIT = "25mb";
const GITHUB_PATH_SEGMENT_PATTERN = /^[A-Za-z0-9._-]{1,100}$/;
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
const USER_ID_PATTERN = /^[a-zA-Z0-9_-]{8,128}$/;
const serverDir = dirname(fileURLToPath(import.meta.url));
const historyDir = join(serverDir, "data");
const historyFile = join(historyDir, "chat-history.json");

const app = express();
const port = Number(process.env.PORT ?? 3001);
const model = process.env.DEEPSEEK_MODEL?.trim() || "deepseek-v4-flash";
const apiKey = process.env.DEEPSEEK_API_KEY;
const contextWindowTokens = MODEL_CONTEXT_WINDOWS[model] ?? null;
const requestBodyLimit = process.env.REQUEST_BODY_LIMIT?.trim() || DEFAULT_REQUEST_BODY_LIMIT;

app.use(cors());
app.use(express.json({ limit: requestBodyLimit }));

const client = apiKey
  ? new OpenAI({
      apiKey,
      baseURL: "https://api.deepseek.com"
    })
  : null;

let store: ChatHistoryStore = await loadHistoryStore();
let writeQueue: Promise<void> = Promise.resolve();

function createId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isValidUserId(value: unknown): value is string {
  return typeof value === "string" && USER_ID_PATTERN.test(value);
}

function parseUserId(value: unknown) {
  return isValidUserId(value) ? value : null;
}

function isValidGithubPathSegment(value: unknown): value is string {
  return typeof value === "string" && GITHUB_PATH_SEGMENT_PATTERN.test(value.trim());
}

function isChatMessage(value: unknown): value is ChatMessage {
  if (!isRecord(value)) {
    return false;
  }

  return (
    (value.role === "user" || value.role === "assistant") &&
    typeof value.content === "string" &&
    value.content.trim().length > 0
  );
}

function normalizeNumber(value: unknown, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : fallback;
}

function normalizeNullableNumber(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

function isSupportedAttachmentName(name: string) {
  const dotIndex = name.lastIndexOf(".");

  if (dotIndex < 0 || dotIndex === name.length - 1) {
    return false;
  }

  return ALLOWED_ATTACHMENT_EXTENSIONS.has(name.slice(dotIndex + 1).toLowerCase());
}

function normalizeAttachment(value: unknown): Attachment | null {
  if (!isRecord(value)) {
    return null;
  }

  const id = typeof value.id === "string" ? value.id.trim() : "";
  const name = typeof value.name === "string" ? value.name.trim() : "";
  const mimeType = typeof value.mimeType === "string" ? value.mimeType.trim() : "";
  const size = typeof value.size === "number" && Number.isInteger(value.size) && value.size >= 0
    ? value.size
    : null;
  const text = typeof value.text === "string" ? value.text : null;
  const actualSize = text ? Buffer.byteLength(text, "utf8") : null;

  if (!id || !name || !mimeType || size === null || text === null || actualSize === null) {
    return null;
  }

  if (!isSupportedAttachmentName(name)) {
    return null;
  }

  if (text.length === 0) {
    return null;
  }

  return {
    id,
    name,
    mimeType,
    size: actualSize,
    text
  };
}

function normalizeAttachmentList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((attachment) => {
    const normalized = normalizeAttachment(attachment);
    return normalized ? [normalized] : [];
  }).slice(0, 1);
}

function normalizeGithubContext(value: unknown): GitHubRepoContext | undefined {
  if (!isRecord(value)) {
    return undefined;
  }

  const owner = typeof value.owner === "string" ? value.owner.trim() : "";
  const repo = typeof value.repo === "string" ? value.repo.trim() : "";

  if (!isValidGithubPathSegment(owner) || !isValidGithubPathSegment(repo)) {
    return undefined;
  }

  return {
    owner,
    repo,
    fullName: typeof value.fullName === "string" && value.fullName.trim() ? value.fullName.trim() : `${owner}/${repo}`,
    description: typeof value.description === "string" ? value.description : null,
    htmlUrl:
      typeof value.htmlUrl === "string" && value.htmlUrl.trim()
        ? value.htmlUrl.trim()
        : `https://github.com/${owner}/${repo}`,
    stars: typeof value.stars === "number" && Number.isInteger(value.stars) && value.stars >= 0 ? value.stars : 0,
    forks: typeof value.forks === "number" && Number.isInteger(value.forks) && value.forks >= 0 ? value.forks : 0,
    openIssues:
      typeof value.openIssues === "number" && Number.isInteger(value.openIssues) && value.openIssues >= 0
        ? value.openIssues
        : 0,
    language: typeof value.language === "string" ? value.language : null,
    defaultBranch:
      typeof value.defaultBranch === "string" && value.defaultBranch.trim() ? value.defaultBranch.trim() : "main",
    visibility:
      value.visibility === "public" || value.visibility === "private" || value.visibility === "internal"
        ? value.visibility
        : "public",
    private: value.private === true,
    updatedAt: typeof value.updatedAt === "string" && value.updatedAt.trim() ? value.updatedAt.trim() : new Date().toISOString(),
    pushedAt: typeof value.pushedAt === "string" && value.pushedAt.trim() ? value.pushedAt.trim() : new Date().toISOString()
  };
}

function validateIncomingAttachments(value: unknown) {
  if (value === undefined) {
    return {
      attachments: [] as Attachment[],
      error: null as string | null
    };
  }

  if (!Array.isArray(value)) {
    return {
      attachments: [] as Attachment[],
      error: "attachments must be an array with at most one text file."
    };
  }

  if (value.length > 1) {
    return {
      attachments: [] as Attachment[],
      error: "Only one attachment is allowed per message."
    };
  }

  if (value.length === 0) {
    return {
      attachments: [] as Attachment[],
      error: null as string | null
    };
  }

  const normalized = normalizeAttachment(value[0]);

  if (!normalized) {
    return {
      attachments: [] as Attachment[],
      error: "Attachment must be a supported non-empty text file."
    };
  }

  return {
    attachments: [normalized],
    error: null as string | null
  };
}

function normalizeMeta(value: unknown): ResponseMeta | undefined {
  if (!isRecord(value)) {
    return undefined;
  }

  return {
    latencyMs: normalizeNumber(value.latencyMs, 0),
    promptTokens: normalizeNullableNumber(value.promptTokens),
    completionTokens: normalizeNullableNumber(value.completionTokens),
    totalTokens: normalizeNullableNumber(value.totalTokens),
    contextTokens: normalizeNullableNumber(value.contextTokens),
    contextWindowTokens: normalizeNullableNumber(value.contextWindowTokens),
    model: typeof value.model === "string" && value.model.trim() ? value.model : model
  };
}

function normalizeStoredMessage(value: unknown): StoredMessage | null {
  if (!isRecord(value)) {
    return null;
  }

  if (value.role !== "user" && value.role !== "assistant") {
    return null;
  }

  if (typeof value.content !== "string") {
    return null;
  }

  const content = value.content.trim();
  const attachments = normalizeAttachmentList(value.attachments);

  if (value.role === "assistant" && !content) {
    return null;
  }

  if (value.role === "user" && !content && attachments.length === 0) {
    return null;
  }

  return {
    id: typeof value.id === "string" && value.id.trim() ? value.id : createId(),
    role: value.role,
    content,
    attachments: attachments.length > 0 ? attachments : undefined,
    inputTokens: normalizeNullableNumber(value.inputTokens),
    meta: normalizeMeta(value.meta),
    githubContext: normalizeGithubContext(value.githubContext)
  };
}

function deriveContextTokensInfo(messages: StoredMessage[]) {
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

function deriveConversationTokens(messages: StoredMessage[]) {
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

function createEmptyState(): UserChatState {
  return {
    messages: [],
    contextTokens: 0,
    contextTokensExact: true,
    conversationTokens: 0,
    conversationTokensExact: true,
    contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS,
    updatedAt: new Date().toISOString()
  };
}

function normalizeUserState(value: unknown): UserChatState {
  if (!isRecord(value)) {
    return createEmptyState();
  }

  const messages = Array.isArray(value.messages)
    ? value.messages.flatMap((message) => {
        const normalized = normalizeStoredMessage(message);
        return normalized ? [normalized] : [];
      })
    : [];

  const derivedContextTokens = deriveContextTokensInfo(messages);
  const contextTokens = normalizeNumber(value.contextTokens, derivedContextTokens.contextTokens);
  const contextTokensExact =
    typeof value.contextTokensExact === "boolean"
      ? value.contextTokensExact
      : derivedContextTokens.contextTokensExact;
  const conversationTokensInfo = deriveConversationTokens(messages);
  const conversationTokens =
    typeof value.conversationTokens === "number" && Number.isFinite(value.conversationTokens)
      ? value.conversationTokens
      : conversationTokensInfo.conversationTokens;
  const conversationTokensExact =
    typeof value.conversationTokensExact === "boolean"
      ? value.conversationTokensExact
      : conversationTokensInfo.conversationTokensExact;
  const contextWindow =
    typeof value.contextWindowTokens === "number" && Number.isFinite(value.contextWindowTokens)
      ? value.contextWindowTokens
      : contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS;

  return {
    messages,
    contextTokens,
    contextTokensExact,
    conversationTokens,
    conversationTokensExact,
    contextWindowTokens: contextWindow,
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
  };
}

function normalizeStore(value: unknown): ChatHistoryStore {
  if (!isRecord(value) || !isRecord(value.users)) {
    return {
      version: 1,
      users: {}
    };
  }

  const users: Record<string, UserChatState> = {};
  for (const [userId, userState] of Object.entries(value.users)) {
    if (isValidUserId(userId)) {
      users[userId] = normalizeUserState(userState);
    }
  }

  return {
    version: 1,
    users
  };
}

async function loadHistoryStore(): Promise<ChatHistoryStore> {
  try {
    const raw = await readFile(historyFile, "utf8");
    return normalizeStore(JSON.parse(raw));
  } catch {
    return {
      version: 1,
      users: {}
    };
  }
}

async function persistHistoryStore() {
  await mkdir(historyDir, { recursive: true });
  const tmpFile = `${historyFile}.tmp`;
  await writeFile(tmpFile, `${JSON.stringify(store, null, 2)}\n`, "utf8");
  await rename(tmpFile, historyFile);
}

function enqueuePersist() {
  writeQueue = writeQueue.then(persistHistoryStore, persistHistoryStore);
  return writeQueue;
}

function getUserState(userId: string) {
  return store.users[userId] ?? createEmptyState();
}

function setUserState(userId: string, state: UserChatState) {
  store.users[userId] = {
    ...state,
    updatedAt: new Date().toISOString()
  };
}

function formatAttachmentForCompletion(attachment: Attachment) {
  return [
    "Attachment metadata:",
    `- name: ${attachment.name}`,
    `- mimeType: ${attachment.mimeType}`,
    `- size: ${attachment.size} bytes`,
    "Attachment content:",
    attachment.text
  ].join("\n");
}

function toCompletionMessages(messages: StoredMessage[]): ChatMessage[] {
  const completionMessages: ChatMessage[] = [];

  for (const message of messages) {
    if (message.role !== "user") {
      completionMessages.push({
        role: message.role,
        content: message.content
      });
      continue;
    }

    const contentParts = [message.content.trim(), ...(message.attachments ?? []).map(formatAttachmentForCompletion)];

    if (message.githubContext) {
      contentParts.push(formatGitHubRepoContextForCompletion(message.githubContext));
    }

    completionMessages.push({
      role: message.role,
      content: contentParts.filter((part) => part.length > 0).join("\n\n")
    });
  }

  return completionMessages;
}

function sendInvalidUserId(response: express.Response) {
  response.status(400).json({
    error: "userId must be an 8-128 character string using letters, numbers, _ or -."
  });
}

function sendInvalidGithubRepo(response: express.Response) {
  response.status(400).json({
    error: "owner and repo must be 1-100 character GitHub path segments using letters, numbers, dot, underscore, or hyphen."
  });
}

app.get("/api/health", (_request, response) => {
  response.json({
    ok: true,
    model,
    configured: Boolean(apiKey),
    contextWindowTokens
  });
});

app.get("/api/mcp/tools", async (_request, response) => {
  try {
    const tools = await listGitHubMcpTools();

    response.json({
      connected: tools.connected,
      tools: tools.tools
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Не удалось подключиться к MCP.";

    response.status(502).json({
      error: message
    });
  }
});

app.post("/api/mcp/github-repo", async (request, response) => {
  const githubRepo = parseGitHubRepoInput(request.body);

  if (!githubRepo) {
    sendInvalidGithubRepo(response);
    return;
  }

  try {
    const githubContext = await callGitHubRepoTool(githubRepo);

    response.json({
      context: githubContext
    });
  } catch (error) {
    if (error instanceof GitHubMcpError) {
      response.status(error.statusCode).json({
        error: error.message
      });
      return;
    }

    const message = error instanceof Error ? error.message : "Не удалось получить GitHub-контекст.";
    response.status(502).json({
      error: message
    });
  }
});

app.get("/api/history", (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  response.json(getUserState(userId));
});

app.put("/api/history", async (request, response) => {
  const userId = parseUserId(request.body?.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);
  if (currentState.messages.length > 0) {
    response.json(currentState);
    return;
  }

  const migratedState = normalizeUserState(request.body?.state);
  setUserState(userId, migratedState);
  await enqueuePersist();

  response.json(store.users[userId]);
});

app.delete("/api/history", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  delete store.users[userId];
  await enqueuePersist();

  response.json(createEmptyState());
});

app.post("/api/chat", async (request, response) => {
  const userId = parseUserId(request.body?.userId);
  const content = typeof request.body?.content === "string" ? request.body.content.trim() : "";
  const attachmentValidation = validateIncomingAttachments(request.body?.attachments);
  const githubRepoInput = request.body?.githubRepo;

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  if (attachmentValidation.error) {
    response.status(400).json({
      error: attachmentValidation.error
    });
    return;
  }

  const githubRepo = githubRepoInput === undefined ? null : parseGitHubRepoInput(githubRepoInput);

  if (githubRepoInput !== undefined && !githubRepo) {
    sendInvalidGithubRepo(response);
    return;
  }

  if (!content && attachmentValidation.attachments.length === 0) {
    response.status(400).json({
      error: "Request body must include text content or one attachment."
    });
    return;
  }

  if (!client) {
    response.status(500).json({
      error: "DEEPSEEK_API_KEY is not configured. Create .env from .env.example."
    });
    return;
  }

  const currentState = getUserState(userId);
  const userMessage: StoredMessage = {
    id: createId(),
    role: "user",
    content,
    attachments: attachmentValidation.attachments.length > 0 ? attachmentValidation.attachments : undefined
  };
  let githubContext: GitHubRepoContext | undefined;

  try {
    if (githubRepo) {
      githubContext = await callGitHubRepoTool(githubRepo);
      userMessage.githubContext = githubContext;
    }
  } catch (error) {
    if (error instanceof GitHubMcpError) {
      response.status(error.statusCode).json({
        error: error.message
      });
      return;
    }

    const message = error instanceof Error ? error.message : "Не удалось получить GitHub-контекст.";
    response.status(502).json({
      error: message
    });
    return;
  }

  const messages = [...currentState.messages, userMessage];
  const startedAt = performance.now();

  try {
    const completion = await client.chat.completions.create({
      model,
      messages: toCompletionMessages(messages),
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

    const latencyMs = Math.round(performance.now() - startedAt);
    const answer = completion.choices[0]?.message?.content?.trim();
    const promptTokens = completion.usage?.prompt_tokens ?? null;
    const completionTokens = completion.usage?.completion_tokens ?? null;
    const totalTokens = completion.usage?.total_tokens ?? null;
    const inputTokens =
      currentState.contextTokensExact &&
      typeof promptTokens === "number" &&
      typeof currentState.contextTokens === "number"
        ? Math.max(0, promptTokens - currentState.contextTokens)
        : null;

    if (!answer) {
      response.status(502).json({
        error: "DeepSeek returned an empty response."
      });
      return;
    }

    const meta: ResponseMeta = {
      latencyMs,
      promptTokens,
      completionTokens,
      totalTokens,
      contextTokens: totalTokens,
      contextWindowTokens,
      model: completion.model ?? model
    };
    const assistantMessage: StoredMessage = {
      id: createId(),
      role: "assistant",
      content: answer,
      meta
    };
    const userMessageWithTokens: StoredMessage = {
      ...userMessage,
      inputTokens,
      githubContext
    };
    const nextState: UserChatState = {
      ...currentState,
      messages: [...currentState.messages, userMessageWithTokens, assistantMessage],
      contextTokens:
        typeof meta.contextTokens === "number" ? meta.contextTokens : currentState.contextTokens,
      contextTokensExact: typeof meta.contextTokens === "number",
      conversationTokens:
        typeof totalTokens === "number"
          ? currentState.conversationTokens + totalTokens
          : currentState.conversationTokens,
      conversationTokensExact:
        currentState.conversationTokensExact && typeof totalTokens === "number",
      contextWindowTokens: meta.contextWindowTokens
    };

    setUserState(userId, nextState);
    await enqueuePersist();

    response.json(store.users[userId]);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";

    response.status(502).json({
      error: message
    });
  }
});

app.listen(port, () => {
  console.log(`DeepSeek chat API listening on http://localhost:${port}`);
});
