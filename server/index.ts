import cors from "cors";
import "dotenv/config";
import express from "express";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

type ChatRole = "user" | "assistant";

type ChatMessage = {
  role: ChatRole;
  content: string;
};

type CompletionRole = ChatRole | "system";

type CompletionMessage = {
  role: CompletionRole;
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

type StoredMessage = ChatMessage & {
  id: string;
  inputTokens?: number | null;
  meta?: ResponseMeta;
};

type ContextSummary = {
  content: string;
  summarizedMessageCount: number;
  updatedAt: string;
};

type SummaryUpdateResult = {
  summary: ContextSummary;
  totalTokens: number | null;
};

type StoredUserChatState = {
  messages: StoredMessage[];
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  contextSummary?: ContextSummary;
  updatedAt: string;
};

type UserChatState = StoredUserChatState;

type ChatHistoryStore = {
  version: 1;
  users: Record<string, StoredUserChatState>;
};

const MODEL_CONTEXT_WINDOWS: Record<string, number> = {
  "deepseek-v4-flash": 1_000_000,
  "deepseek-v4-pro": 1_000_000,
  "deepseek-chat": 1_000_000,
  "deepseek-reasoner": 1_000_000
};

const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const RAW_CONTEXT_MESSAGE_LIMIT = 5;
const PROMPT_RAW_MESSAGE_LIMIT = RAW_CONTEXT_MESSAGE_LIMIT - 2;
const USER_ID_PATTERN = /^[a-zA-Z0-9_-]{8,128}$/;
const serverDir = dirname(fileURLToPath(import.meta.url));
const historyDir = join(serverDir, "data");
const historyFile = join(historyDir, "chat-history.json");

const app = express();
const port = Number(process.env.PORT ?? 3001);
const model = process.env.DEEPSEEK_MODEL?.trim() || "deepseek-v4-flash";
const apiKey = process.env.DEEPSEEK_API_KEY;
const contextWindowTokens = MODEL_CONTEXT_WINDOWS[model] ?? null;

app.use(cors());
app.use(express.json({ limit: "1mb" }));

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

function normalizeContextSummary(value: unknown): ContextSummary | undefined {
  if (!isRecord(value)) {
    return undefined;
  }

  const summarizedMessageCount =
    typeof value.summarizedMessageCount === "number" &&
    Number.isFinite(value.summarizedMessageCount) &&
    value.summarizedMessageCount >= 0
      ? Math.floor(value.summarizedMessageCount)
      : null;
  const content = typeof value.content === "string" ? value.content.trim() : "";

  if (!content || summarizedMessageCount === null) {
    return undefined;
  }

  return {
    content,
    summarizedMessageCount,
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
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
  if (!isRecord(value) || !isChatMessage(value)) {
    return null;
  }

  const record = value as Record<string, unknown> & ChatMessage;

  return {
    id: typeof record.id === "string" && record.id.trim() ? record.id : createId(),
    role: record.role,
    content: record.content.trim(),
    inputTokens: normalizeNullableNumber(record.inputTokens),
    meta: normalizeMeta(record.meta)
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

function createEmptyState(): StoredUserChatState {
  return {
    messages: [],
    contextTokens: 0,
    contextTokensExact: true,
    conversationTokens: 0,
    conversationTokensExact: true,
    contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS,
    contextSummary: undefined,
    updatedAt: new Date().toISOString()
  };
}

function normalizeUserState(value: unknown): StoredUserChatState {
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
  const contextSummary = normalizeContextSummary(value.contextSummary);

  return {
    messages,
    contextTokens,
    contextTokensExact,
    conversationTokens,
    conversationTokensExact,
    contextWindowTokens: contextWindow,
    contextSummary,
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
  };
}

function normalizeClientUserState(value: unknown): StoredUserChatState {
  const normalized = normalizeUserState(value);

  return {
    ...normalized,
    contextSummary: undefined
  };
}

function normalizeStore(value: unknown): ChatHistoryStore {
  if (!isRecord(value) || !isRecord(value.users)) {
    return {
      version: 1,
      users: {}
    };
  }

  const users: Record<string, StoredUserChatState> = {};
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

function setUserState(userId: string, state: StoredUserChatState) {
  store.users[userId] = {
    ...state,
    updatedAt: new Date().toISOString()
  };
}

function toCompletionMessages(messages: StoredMessage[], systemMessage?: string): CompletionMessage[] {
  const completionMessages: CompletionMessage[] = [];

  if (systemMessage) {
    completionMessages.push({
      role: "system",
      content: systemMessage
    });
  }

  for (const message of messages) {
    completionMessages.push({
      role: message.role,
      content: message.content
    });
  }

  return completionMessages;
}

function buildSummaryUpdatePrompt(
  previousSummary: ContextSummary | undefined,
  messages: StoredMessage[]
) {
  const previousSummaryText = previousSummary?.content.trim() || "(none)";
  const messageBlock = messages
    .map((message, index) => `${index + 1}. ${message.role}: ${message.content}`)
    .join("\n");

  return [
    "Existing summary to carry forward:",
    previousSummaryText,
    "",
    "New raw messages to fold into the summary:",
    messageBlock || "(none)"
  ].join("\n");
}

function splitContextMessages(
  messages: StoredMessage[],
  newUserMessage: StoredMessage,
  summarizedMessageCount: number
) {
  const promptExistingMessages = messages.slice(-PROMPT_RAW_MESSAGE_LIMIT);
  const promptMessages = [...promptExistingMessages, newUserMessage];
  const promptCutoff = Math.max(0, messages.length - promptExistingMessages.length);
  // Legacy full-history states may already have a summarized prefix. Once the state is compact,
  // always summarize only the raw messages that fall out of the prompt tail.
  const logicalSummaryStart =
    messages.length > RAW_CONTEXT_MESSAGE_LIMIT
      ? Math.min(summarizedMessageCount, promptCutoff)
      : 0;
  const messagesToSummarize = messages.slice(logicalSummaryStart, promptCutoff);

  return {
    promptMessages,
    messagesToSummarize
  };
}

async function updateContextSummary(
  previousSummary: ContextSummary | undefined,
  messages: StoredMessage[]
): Promise<SummaryUpdateResult> {
  if (!client) {
    throw new Error("DEEPSEEK_API_KEY is not configured. Create .env from .env.example.");
  }

  const summaryPrompt = buildSummaryUpdatePrompt(previousSummary, messages);

  const completion = await client.chat.completions.create({
    model,
    messages: [
      {
        role: "system",
        content:
          "You maintain a hidden running summary of a chat conversation for internal context. " +
          "Rewrite the running summary by carrying the existing summary forward and folding in only the new raw messages below. " +
          "Do not replace the summary with the new messages alone. Keep it concise but complete. " +
          "Preserve facts, decisions, preferences, unresolved questions, names, and constraints. " +
          "Do not mention that you are a summary. Output only the updated summary text."
      },
      {
        role: "user",
        content: summaryPrompt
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
  const totalTokens = completion.usage?.total_tokens ?? null;

  if (!summary) {
    throw new Error("DeepSeek returned an empty summary.");
  }

  return {
    summary: {
      content: summary,
      summarizedMessageCount: previousSummary
        ? previousSummary.summarizedMessageCount + messages.length
        : messages.length,
      updatedAt: new Date().toISOString()
    },
    totalTokens
  };
}

function toPublicState(state: StoredUserChatState): UserChatState {
  return {
    ...state,
    messages: state.messages.slice(-RAW_CONTEXT_MESSAGE_LIMIT)
  };
}

function sendInvalidUserId(response: express.Response) {
  response.status(400).json({
    error: "userId must be an 8-128 character string using letters, numbers, _ or -."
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

app.get("/api/history", (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  response.json(toPublicState(getUserState(userId)));
});

app.put("/api/history", async (request, response) => {
  const userId = parseUserId(request.body?.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);
  if (currentState.messages.length > 0) {
    response.json(toPublicState(currentState));
    return;
  }

  const migratedState = normalizeClientUserState(request.body?.state);
  setUserState(userId, migratedState);
  await enqueuePersist();

  response.json(toPublicState(store.users[userId]));
});

app.delete("/api/history", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  delete store.users[userId];
  await enqueuePersist();

  response.json(toPublicState(createEmptyState()));
});

app.post("/api/chat", async (request, response) => {
  const userId = parseUserId(request.body?.userId);
  const content = typeof request.body?.content === "string" ? request.body.content.trim() : "";

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  if (!content) {
    response.status(400).json({
      error: "Request body must include non-empty content."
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
    content
  };
  const startedAt = performance.now();
  const summarizedMessageCount = currentState.contextSummary?.summarizedMessageCount ?? 0;
  const { promptMessages, messagesToSummarize } = splitContextMessages(
    currentState.messages,
    userMessage,
    summarizedMessageCount
  );

  try {
    let summaryUpdate: SummaryUpdateResult | null = null;
    let nextSummary = currentState.contextSummary;

    if (messagesToSummarize.length > 0) {
      summaryUpdate = await updateContextSummary(
        currentState.contextSummary,
        messagesToSummarize
      );
      nextSummary = summaryUpdate.summary;
    }

    const summaryContent = nextSummary?.content.trim() || "";
    const hiddenSummaryUsed = Boolean(nextSummary);
    const completionMessages = toCompletionMessages(
      promptMessages,
      summaryContent ? `Hidden conversation summary:\n${summaryContent}` : undefined
    );

    const completion = await client.chat.completions.create({
      model,
      messages: completionMessages,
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
    const summaryTokens = summaryUpdate?.totalTokens ?? null;
    const inputTokens =
      !hiddenSummaryUsed &&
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
      inputTokens
    };
    const nextState: StoredUserChatState = {
      ...currentState,
      messages: [...currentState.messages, userMessageWithTokens, assistantMessage].slice(
        -RAW_CONTEXT_MESSAGE_LIMIT
      ),
      contextSummary: nextSummary ?? currentState.contextSummary,
      contextTokens:
        typeof meta.contextTokens === "number" ? meta.contextTokens : currentState.contextTokens,
      contextTokensExact: typeof meta.contextTokens === "number",
      conversationTokens:
        currentState.conversationTokens +
        (typeof totalTokens === "number" ? totalTokens : 0) +
        (typeof summaryTokens === "number" ? summaryTokens : 0),
      conversationTokensExact:
        currentState.conversationTokensExact &&
        typeof totalTokens === "number" &&
        (summaryUpdate === null || typeof summaryTokens === "number"),
      contextWindowTokens: meta.contextWindowTokens
    };

    setUserState(userId, nextState);
    await enqueuePersist();

    response.json(toPublicState(store.users[userId]));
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
