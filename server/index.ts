import cors from "cors";
import "dotenv/config";
import express from "express";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

type ChatRole = "user" | "assistant";
type CompletionRole = ChatRole | "system";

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

type StoredMessage = ChatMessage & {
  id: string;
  attachments?: Attachment[];
  inputTokens?: number | null;
  meta?: ResponseMeta;
};

type WorkingMemoryState = {
  title: string;
  goal: string;
  status: string;
  constraints: string[];
  decisions: string[];
  taskFacts: string[];
  relevantFiles: string[];
  openQuestions: string[];
  nextSteps: string[];
  updatedAt: string;
};

type LongTermMemoryState = {
  profileFacts: string[];
  preferences: string[];
  decisions: string[];
  knowledge: string[];
  updatedAt: string;
};

type UserChatState = {
  messages: StoredMessage[];
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  memoryTokens: number;
  memoryTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt: string;
};

type PersistedStore<T> = {
  version: 1;
  users: Record<string, T>;
};

type ShortTermMemorySnapshot = {
  messageCount: number;
  userMessageCount: number;
  assistantMessageCount: number;
  latestPreviews: Array<{
    id: string;
    role: ChatRole;
    content: string;
    attachmentNames: string[];
  }>;
  updatedAt: string;
};

type MemorySnapshot = {
  shortTerm: ShortTermMemorySnapshot;
  workingMemory: WorkingMemoryState;
  longTermMemory: LongTermMemoryState;
};

type ChatSnapshot = UserChatState & {
  memory: MemorySnapshot;
  memoryUpdateError?: string | null;
};

type MemoryClassificationUpdate = {
  shortTerm?: {
    notes?: unknown;
  };
  workingMemory?: Partial<WorkingMemoryState>;
  longTermMemory?: Partial<LongTermMemoryState>;
};

type MemoryClassificationResult = {
  error: string | null;
  totalTokens: number | null;
  totalTokensExact: boolean;
};

const MODEL_CONTEXT_WINDOWS: Record<string, number> = {
  "deepseek-v4-flash": 1_000_000,
  "deepseek-v4-pro": 1_000_000,
  "deepseek-chat": 1_000_000,
  "deepseek-reasoner": 1_000_000
};

const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const DEFAULT_REQUEST_BODY_LIMIT = "25mb";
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
const workingMemoryFile = join(historyDir, "working-memory.json");
const longTermMemoryFile = join(historyDir, "long-term-memory.json");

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

let historyStore: PersistedStore<UserChatState> = await loadHistoryStore();
let workingMemoryStore: PersistedStore<WorkingMemoryState> = await loadWorkingMemoryStore();
let longTermMemoryStore: PersistedStore<LongTermMemoryState> = await loadLongTermMemoryStore();
let writeQueue: Promise<void> = Promise.resolve();
let workingMemoryWriteQueue: Promise<void> = Promise.resolve();
let longTermMemoryWriteQueue: Promise<void> = Promise.resolve();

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

function normalizeString(value: unknown) {
  return typeof value === "string" ? value.trim() : "";
}

function normalizeStringList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  const result: string[] = [];

  for (const entry of value) {
    const normalized = normalizeString(entry);

    if (!normalized || result.includes(normalized)) {
      continue;
    }

    result.push(normalized);
  }

  return result;
}

function createEmptyWorkingMemoryState(): WorkingMemoryState {
  return {
    title: "",
    goal: "",
    status: "",
    constraints: [],
    decisions: [],
    taskFacts: [],
    relevantFiles: [],
    openQuestions: [],
    nextSteps: [],
    updatedAt: new Date().toISOString()
  };
}

function createEmptyLongTermMemoryState(): LongTermMemoryState {
  return {
    profileFacts: [],
    preferences: [],
    decisions: [],
    knowledge: [],
    updatedAt: new Date().toISOString()
  };
}

function normalizeWorkingMemoryState(value: unknown): WorkingMemoryState {
  if (!isRecord(value)) {
    return createEmptyWorkingMemoryState();
  }

  return {
    title: normalizeString(value.title),
    goal: normalizeString(value.goal),
    status: normalizeString(value.status),
    constraints: normalizeStringList(value.constraints),
    decisions: normalizeStringList(value.decisions),
    taskFacts: normalizeStringList(value.taskFacts),
    relevantFiles: normalizeStringList(value.relevantFiles),
    openQuestions: normalizeStringList(value.openQuestions),
    nextSteps: normalizeStringList(value.nextSteps),
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
  };
}

function normalizeLongTermMemoryState(value: unknown): LongTermMemoryState {
  if (!isRecord(value)) {
    return createEmptyLongTermMemoryState();
  }

  return {
    profileFacts: normalizeStringList(value.profileFacts),
    preferences: normalizeStringList(value.preferences),
    decisions: normalizeStringList(value.decisions),
    knowledge: normalizeStringList(value.knowledge),
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
  };
}

function normalizePersistedStore<T>(
  value: unknown,
  normalizeUserState: (userState: unknown) => T
): PersistedStore<T> {
  if (!isRecord(value) || !isRecord(value.users)) {
    return {
      version: 1,
      users: {}
    };
  }

  const users: Record<string, T> = {};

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
    meta: normalizeMeta(value.meta)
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
    memoryTokens: 0,
    memoryTokensExact: true,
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
  const persistedConversationTokens =
    typeof value.conversationTokens === "number" && Number.isFinite(value.conversationTokens)
      ? Math.max(0, value.conversationTokens)
      : null;
  const hasPersistedMemoryTokens =
    typeof value.memoryTokens === "number" && Number.isFinite(value.memoryTokens);
  const memoryTokens = hasPersistedMemoryTokens
    ? Math.max(0, value.memoryTokens as number)
    : Math.max(
        0,
        (persistedConversationTokens ?? conversationTokensInfo.conversationTokens) -
          conversationTokensInfo.conversationTokens
      );
  const memoryTokensExact =
    typeof value.memoryTokensExact === "boolean"
      ? value.memoryTokensExact
      : typeof value.conversationTokensExact === "boolean"
        ? value.conversationTokensExact
        : true;
  const contextWindow =
    typeof value.contextWindowTokens === "number" && Number.isFinite(value.contextWindowTokens)
      ? value.contextWindowTokens
      : contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS;

  return {
    messages,
    contextTokens,
    contextTokensExact,
    conversationTokens: conversationTokensInfo.conversationTokens,
    conversationTokensExact: conversationTokensInfo.conversationTokensExact,
    memoryTokens,
    memoryTokensExact,
    contextWindowTokens: contextWindow,
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
  };
}

function hasWorkingMemoryContent(memory: WorkingMemoryState) {
  return Boolean(
    memory.title ||
      memory.goal ||
      memory.status ||
      memory.constraints.length ||
      memory.decisions.length ||
      memory.taskFacts.length ||
      memory.relevantFiles.length ||
      memory.openQuestions.length ||
      memory.nextSteps.length
  );
}

function hasLongTermMemoryContent(memory: LongTermMemoryState) {
  return Boolean(
    memory.profileFacts.length ||
      memory.preferences.length ||
      memory.decisions.length ||
      memory.knowledge.length
  );
}

function summarizeShortTerm(messages: StoredMessage[], updatedAt: string): ShortTermMemorySnapshot {
  const latestPreviews = messages.slice(-4).map((message) => ({
    id: message.id,
    role: message.role,
    content: message.content.trim().slice(0, 180),
    attachmentNames: message.attachments?.map((attachment) => attachment.name) ?? []
  }));

  return {
    messageCount: messages.length,
    userMessageCount: messages.filter((message) => message.role === "user").length,
    assistantMessageCount: messages.filter((message) => message.role === "assistant").length,
    latestPreviews,
    updatedAt
  };
}

function buildMemorySnapshot(userId: string, state: UserChatState): MemorySnapshot {
  return {
    shortTerm: summarizeShortTerm(state.messages, state.updatedAt),
    workingMemory: workingMemoryStore.users[userId] ?? createEmptyWorkingMemoryState(),
    longTermMemory: longTermMemoryStore.users[userId] ?? createEmptyLongTermMemoryState()
  };
}

function buildChatSnapshot(userId: string, state: UserChatState, memoryUpdateError?: string | null): ChatSnapshot {
  return {
    ...state,
    memory: buildMemorySnapshot(userId, state),
    memoryUpdateError: memoryUpdateError ?? null
  };
}

async function loadHistoryStore(): Promise<PersistedStore<UserChatState>> {
  try {
    const raw = await readFile(historyFile, "utf8");
    return normalizePersistedStore(JSON.parse(raw), normalizeUserState);
  } catch {
    return {
      version: 1,
      users: {}
    };
  }
}

async function loadWorkingMemoryStore(): Promise<PersistedStore<WorkingMemoryState>> {
  try {
    const raw = await readFile(workingMemoryFile, "utf8");
    return normalizePersistedStore(JSON.parse(raw), normalizeWorkingMemoryState);
  } catch {
    return {
      version: 1,
      users: {}
    };
  }
}

async function loadLongTermMemoryStore(): Promise<PersistedStore<LongTermMemoryState>> {
  try {
    const raw = await readFile(longTermMemoryFile, "utf8");
    return normalizePersistedStore(JSON.parse(raw), normalizeLongTermMemoryState);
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
  await writeFile(tmpFile, `${JSON.stringify(historyStore, null, 2)}\n`, "utf8");
  await rename(tmpFile, historyFile);
}

async function persistWorkingMemoryStore() {
  await mkdir(historyDir, { recursive: true });
  const tmpFile = `${workingMemoryFile}.tmp`;
  await writeFile(tmpFile, `${JSON.stringify(workingMemoryStore, null, 2)}\n`, "utf8");
  await rename(tmpFile, workingMemoryFile);
}

async function persistLongTermMemoryStore() {
  await mkdir(historyDir, { recursive: true });
  const tmpFile = `${longTermMemoryFile}.tmp`;
  await writeFile(tmpFile, `${JSON.stringify(longTermMemoryStore, null, 2)}\n`, "utf8");
  await rename(tmpFile, longTermMemoryFile);
}

function enqueueHistoryPersist() {
  writeQueue = writeQueue.then(persistHistoryStore, persistHistoryStore);
  return writeQueue;
}

function enqueueWorkingMemoryPersist() {
  workingMemoryWriteQueue = workingMemoryWriteQueue.then(
    persistWorkingMemoryStore,
    persistWorkingMemoryStore
  );
  return workingMemoryWriteQueue;
}

function enqueueLongTermMemoryPersist() {
  longTermMemoryWriteQueue = longTermMemoryWriteQueue.then(
    persistLongTermMemoryStore,
    persistLongTermMemoryStore
  );
  return longTermMemoryWriteQueue;
}

function getUserState(userId: string) {
  return historyStore.users[userId] ?? createEmptyState();
}

function setUserState(userId: string, state: UserChatState) {
  historyStore.users[userId] = {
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

function toCompletionMessages(messages: StoredMessage[]): Array<{ role: CompletionRole; content: string }> {
  return messages.map((message) => {
    if (message.role !== "user" || !message.attachments?.length) {
      return {
        role: message.role,
        content: message.content
      };
    }

    const contentParts = [message.content.trim(), ...message.attachments.map(formatAttachmentForCompletion)].filter(
      (part) => part.length > 0
    );

    return {
      role: message.role,
      content: contentParts.join("\n\n")
    };
  });
}

function sendInvalidUserId(response: express.Response) {
  response.status(400).json({
    error: "userId must be an 8-128 character string using letters, numbers, _ or -."
  });
}

function normalizeMemoryClassificationUpdate(value: unknown): MemoryClassificationUpdate | null {
  if (!isRecord(value)) {
    return null;
  }

  return {
    shortTerm: isRecord(value.shortTerm)
      ? {
          notes: value.shortTerm.notes
        }
      : undefined,
    workingMemory: isRecord(value.workingMemory) ? (value.workingMemory as Partial<WorkingMemoryState>) : undefined,
    longTermMemory: isRecord(value.longTermMemory)
      ? (value.longTermMemory as Partial<LongTermMemoryState>)
      : undefined
  };
}

function mergeStringField(existing: string, incoming: unknown) {
  const normalized = normalizeString(incoming);
  return normalized ? normalized : existing;
}

function mergeStringListField(existing: string[], incoming: unknown) {
  if (!Array.isArray(incoming)) {
    return existing;
  }

  const next = [...existing];

  for (const value of normalizeStringList(incoming)) {
    if (!next.includes(value)) {
      next.push(value);
    }
  }

  return next;
}

function applyWorkingMemoryUpdate(
  existing: WorkingMemoryState,
  patch: Partial<WorkingMemoryState>
) {
  const next: WorkingMemoryState = {
    ...existing,
    title: mergeStringField(existing.title, patch.title),
    goal: mergeStringField(existing.goal, patch.goal),
    status: mergeStringField(existing.status, patch.status),
    constraints: mergeStringListField(existing.constraints, patch.constraints),
    decisions: mergeStringListField(existing.decisions, patch.decisions),
    taskFacts: mergeStringListField(existing.taskFacts, patch.taskFacts),
    relevantFiles: mergeStringListField(existing.relevantFiles, patch.relevantFiles),
    openQuestions: mergeStringListField(existing.openQuestions, patch.openQuestions),
    nextSteps: mergeStringListField(existing.nextSteps, patch.nextSteps),
    updatedAt: existing.updatedAt
  };

  const changed =
    next.title !== existing.title ||
    next.goal !== existing.goal ||
    next.status !== existing.status ||
    next.updatedAt !== existing.updatedAt ||
    next.constraints.join("\u0000") !== existing.constraints.join("\u0000") ||
    next.decisions.join("\u0000") !== existing.decisions.join("\u0000") ||
    next.taskFacts.join("\u0000") !== existing.taskFacts.join("\u0000") ||
    next.relevantFiles.join("\u0000") !== existing.relevantFiles.join("\u0000") ||
    next.openQuestions.join("\u0000") !== existing.openQuestions.join("\u0000") ||
    next.nextSteps.join("\u0000") !== existing.nextSteps.join("\u0000");

  return {
    state: changed ? { ...next, updatedAt: new Date().toISOString() } : existing,
    changed
  };
}

function applyLongTermMemoryUpdate(existing: LongTermMemoryState, patch: Partial<LongTermMemoryState>) {
  const next: LongTermMemoryState = {
    ...existing,
    profileFacts: mergeStringListField(existing.profileFacts, patch.profileFacts),
    preferences: mergeStringListField(existing.preferences, patch.preferences),
    decisions: mergeStringListField(existing.decisions, patch.decisions),
    knowledge: mergeStringListField(existing.knowledge, patch.knowledge),
    updatedAt: existing.updatedAt
  };

  const changed =
    next.profileFacts.join("\u0000") !== existing.profileFacts.join("\u0000") ||
    next.preferences.join("\u0000") !== existing.preferences.join("\u0000") ||
    next.decisions.join("\u0000") !== existing.decisions.join("\u0000") ||
    next.knowledge.join("\u0000") !== existing.knowledge.join("\u0000");

  return {
    state: changed ? { ...next, updatedAt: new Date().toISOString() } : existing,
    changed
  };
}

function extractJsonObject(text: string) {
  const trimmed = text.trim();
  if (!trimmed) {
    return null;
  }

  try {
    return JSON.parse(trimmed) as unknown;
  } catch {
    const start = trimmed.indexOf("{");
    const end = trimmed.lastIndexOf("}");

    if (start < 0 || end <= start) {
      return null;
    }

    try {
      return JSON.parse(trimmed.slice(start, end + 1)) as unknown;
    } catch {
      return null;
    }
  }
}

function buildMemoryClassificationPrompt(
  currentWorkingMemory: WorkingMemoryState,
  currentLongTermMemory: LongTermMemoryState,
  userMessage: StoredMessage,
  assistantMessage: StoredMessage
) {
  return [
    "You are a memory classifier for a chat app.",
    "Return only JSON with the exact top-level keys: shortTerm, workingMemory, longTermMemory.",
    "Use shortTerm for ephemeral facts that should stay only in raw chat history.",
    "Use workingMemory for the active task card. Update title, goal, status, constraints, decisions, taskFacts, relevantFiles, openQuestions, and nextSteps when the exchange changes them.",
    "Use longTermMemory for stable profile facts, preferences, decisions, and knowledge.",
    "Only include fields that should change. Omit unchanged fields.",
    "Do not invent facts. Prefer concise strings and short arrays.",
    "",
    "Current working memory:",
    JSON.stringify(currentWorkingMemory),
    "",
    "Current long-term memory:",
    JSON.stringify(currentLongTermMemory),
    "",
    "Latest exchange:",
    JSON.stringify(toCompletionMessages([userMessage, assistantMessage]))
  ].join("\n");
}

async function classifyAndPersistMemory(
  userId: string,
  currentWorkingMemory: WorkingMemoryState,
  currentLongTermMemory: LongTermMemoryState,
  userMessage: StoredMessage,
  assistantMessage: StoredMessage
): Promise<MemoryClassificationResult> {
  if (!client) {
    return {
      error: "DEEPSEEK_API_KEY is not configured. Create .env from .env.example.",
      totalTokens: null,
      totalTokensExact: false
    };
  }

  try {
    const completion = await client.chat.completions.create({
      model,
      messages: [
        {
          role: "system",
          content: buildMemoryClassificationPrompt(
            currentWorkingMemory,
            currentLongTermMemory,
            userMessage,
            assistantMessage
          )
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

    const totalTokens = completion.usage?.total_tokens ?? null;
    const rawClassification = completion.choices[0]?.message?.content ?? "";
    const parsedClassification = normalizeMemoryClassificationUpdate(extractJsonObject(rawClassification));

    if (!parsedClassification) {
      return {
        error: "Memory classifier returned invalid JSON.",
        totalTokens,
        totalTokensExact: typeof totalTokens === "number"
      };
    }

    const workingPatch = parsedClassification.workingMemory;
    const longTermPatch = parsedClassification.longTermMemory;

    if (workingPatch) {
      const currentWorking = workingMemoryStore.users[userId] ?? createEmptyWorkingMemoryState();
      const mergedWorking = applyWorkingMemoryUpdate(currentWorking, workingPatch);

      if (mergedWorking.changed) {
        workingMemoryStore.users[userId] = mergedWorking.state;
        await enqueueWorkingMemoryPersist();
      }
    }

    if (longTermPatch) {
      const currentLongTerm = longTermMemoryStore.users[userId] ?? createEmptyLongTermMemoryState();
      const mergedLongTerm = applyLongTermMemoryUpdate(currentLongTerm, longTermPatch);

      if (mergedLongTerm.changed) {
        longTermMemoryStore.users[userId] = mergedLongTerm.state;
        await enqueueLongTermMemoryPersist();
      }
    }

    return {
      error: null as string | null,
      totalTokens,
      totalTokensExact: typeof totalTokens === "number"
    };
  } catch (error) {
    return {
      error: error instanceof Error ? error.message : "Unknown memory update error.",
      totalTokens: null,
      totalTokensExact: false
    };
  }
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

  const state = getUserState(userId);
  response.json(buildChatSnapshot(userId, state));
});

app.get("/api/memory", (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const state = getUserState(userId);
  response.json(buildMemorySnapshot(userId, state));
});

app.put("/api/history", async (request, response) => {
  const userId = parseUserId(request.body?.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);
  if (currentState.messages.length > 0) {
    response.json(buildChatSnapshot(userId, currentState));
    return;
  }

  const migratedState = normalizeUserState(request.body?.state);
  setUserState(userId, migratedState);
  await enqueueHistoryPersist();

  response.json(buildChatSnapshot(userId, historyStore.users[userId]));
});

app.delete("/api/history", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);
  setUserState(userId, {
    ...currentState,
    messages: [],
    contextTokens: 0,
    contextTokensExact: true,
    conversationTokens: 0,
    conversationTokensExact: true,
    memoryTokens: 0,
    memoryTokensExact: true,
    updatedAt: new Date().toISOString()
  });
  await enqueueHistoryPersist();

  response.json(buildChatSnapshot(userId, historyStore.users[userId]));
});

app.delete("/api/memory/working", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  workingMemoryStore.users[userId] = createEmptyWorkingMemoryState();
  await enqueueWorkingMemoryPersist();

  const state = getUserState(userId);
  response.json({
    ...buildChatSnapshot(userId, state)
  });
});

app.delete("/api/memory/long-term", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  longTermMemoryStore.users[userId] = createEmptyLongTermMemoryState();
  await enqueueLongTermMemoryPersist();

  const state = getUserState(userId);
  response.json({
    ...buildChatSnapshot(userId, state)
  });
});

app.post("/api/chat", async (request, response) => {
  const userId = parseUserId(request.body?.userId);
  const content = typeof request.body?.content === "string" ? request.body.content.trim() : "";
  const attachmentValidation = validateIncomingAttachments(request.body?.attachments);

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
  const messages = [...currentState.messages, userMessage];
  const workingMemory = workingMemoryStore.users[userId] ?? createEmptyWorkingMemoryState();
  const longTermMemory = longTermMemoryStore.users[userId] ?? createEmptyLongTermMemoryState();
  const memoryMessages: Array<{ role: CompletionRole; content: string }> = [];

  if (hasLongTermMemoryContent(longTermMemory)) {
    memoryMessages.push({
      role: "system",
      content: [
        "Long-term memory profile:",
        JSON.stringify(longTermMemory)
      ].join("\n")
    });
  }

  if (hasWorkingMemoryContent(workingMemory)) {
    memoryMessages.push({
      role: "system",
      content: [
        "Working memory task card:",
        JSON.stringify(workingMemory)
      ].join("\n")
    });
  }

  const startedAt = performance.now();

  try {
    const completion = await client.chat.completions.create({
      model,
      messages: [...memoryMessages, ...toCompletionMessages(messages)],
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
      memoryMessages.length === 0 &&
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
    await enqueueHistoryPersist();

    const memoryUpdate = await classifyAndPersistMemory(
      userId,
      workingMemory,
      longTermMemory,
      userMessageWithTokens,
      assistantMessage
    );

    const classificationTokensKnown = typeof memoryUpdate.totalTokens === "number";
    const classificationTokens = classificationTokensKnown ? (memoryUpdate.totalTokens as number) : 0;
    const updatedNextState: UserChatState = {
      ...nextState,
      memoryTokens: nextState.memoryTokens + classificationTokens,
      memoryTokensExact:
        nextState.memoryTokensExact &&
        classificationTokensKnown &&
        memoryUpdate.totalTokensExact
    };

    setUserState(userId, updatedNextState);
    await enqueueHistoryPersist();

    response.json(buildChatSnapshot(userId, historyStore.users[userId], memoryUpdate.error));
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
