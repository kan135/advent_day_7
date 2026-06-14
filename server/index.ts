import cors from "cors";
import "dotenv/config";
import express from "express";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";
import {
  hasBareStickyFactAnswers,
  hasForbiddenStickyFactKeys,
  normalizeStickyFacts,
  parseFactsJsonPayload
} from "./sticky-facts";

type ChatRole = "user" | "assistant";
type CompletionRole = ChatRole | "system";
type ContextStrategy = "sliding-window" | "sticky-facts" | "branching";

type Attachment = {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  text: string;
};

type ChatMessage = {
  role: CompletionRole;
  content: string;
};

type CompletionMessage = ChatMessage;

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

type ConversationState = {
  messages: StoredMessage[];
  facts: Record<string, string>;
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt: string;
};

type BranchSummary = {
  messageCount: number;
  updatedAt: string;
};

type BranchMap = Record<string, ConversationState>;

type UserChatState = ConversationState & {
  strategy: ContextStrategy;
  activeBranchId: string | null;
  branches: BranchMap;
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
const CONTEXT_MESSAGE_WINDOW = 5;
const DEFAULT_REQUEST_BODY_LIMIT = "25mb";
const DEFAULT_STRATEGY: ContextStrategy = "sliding-window";
const BRANCH_IDS = ["branch-a", "branch-b"];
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
const BRANCH_ID_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/;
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

function normalizeStrategy(value: unknown): ContextStrategy {
  if (value === "sticky-facts" || value === "branching" || value === "sliding-window") {
    return value;
  }

  return DEFAULT_STRATEGY;
}

function parseRequestedStrategy(value: unknown) {
  if (value === "sticky-facts" || value === "branching" || value === "sliding-window") {
    return value;
  }

  return null;
}

function normalizeFacts(value: unknown) {
  return normalizeStickyFacts(value);
}

function normalizeBranchId(value: unknown) {
  return typeof value === "string" && BRANCH_ID_PATTERN.test(value) ? value : null;
}

function trimConversationMessages(messages: StoredMessage[], limit = CONTEXT_MESSAGE_WINDOW) {
  if (messages.length <= limit) {
    return messages;
  }

  return messages.slice(messages.length - limit);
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

function createEmptyConversationState(): ConversationState {
  return {
    messages: [],
    facts: {},
    contextTokens: 0,
    contextTokensExact: true,
    conversationTokens: 0,
    conversationTokensExact: true,
    contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS,
    updatedAt: new Date().toISOString()
  };
}

function createEmptyUserState(strategy: ContextStrategy = DEFAULT_STRATEGY): UserChatState {
  return {
    ...createEmptyConversationState(),
    strategy,
    activeBranchId: null,
    branches: {}
  };
}

function normalizeConversationState(value: unknown): ConversationState {
  if (!isRecord(value)) {
    return createEmptyConversationState();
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
    facts: normalizeFacts(value.facts),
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

function normalizeBranchMap(value: unknown) {
  if (!isRecord(value)) {
    return {};
  }

  const branches: BranchMap = {};

  for (const [branchId, branchState] of Object.entries(value)) {
    if (!BRANCH_ID_PATTERN.test(branchId)) {
      continue;
    }

    branches[branchId] = normalizeConversationState(branchState);
  }

  return branches;
}

function normalizeUserState(value: unknown): UserChatState {
  if (!isRecord(value)) {
    return createEmptyUserState();
  }

  const strategy = normalizeStrategy(value.strategy);
  const baseState = normalizeConversationState(value);

  if (strategy === "branching") {
    const branches = normalizeBranchMap(value.branches);
    const activeBranchId = normalizeBranchId(value.activeBranchId) ?? Object.keys(branches)[0] ?? null;
    const activeBranchState = activeBranchId ? branches[activeBranchId] : null;

    if (!activeBranchState) {
      return {
        ...baseState,
        strategy: "branching",
        activeBranchId: null,
        branches
      };
    }

    return {
      ...activeBranchState,
      strategy: "branching",
      activeBranchId,
      branches
    };
  }

  return {
    ...baseState,
    strategy,
    activeBranchId: null,
    branches: {}
  };
}

function normalizeClientUserState(value: unknown): UserChatState {
  const strategy = normalizeStrategy(isRecord(value) ? value.strategy : undefined);
  const baseState = normalizeConversationState(value);

  return {
    ...baseState,
    facts: {},
    strategy,
    activeBranchId: null,
    branches: {}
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
  return store.users[userId] ?? createEmptyUserState();
}

function setUserState(userId: string, state: UserChatState) {
  store.users[userId] = {
    ...state,
    updatedAt: new Date().toISOString()
  };
}

function summarizeBranches(branches: BranchMap) {
  const summaries: Record<string, BranchSummary> = {};

  for (const [branchId, branchState] of Object.entries(branches)) {
    summaries[branchId] = {
      messageCount: branchState.messages.length,
      updatedAt: branchState.updatedAt
    };
  }

  return summaries;
}

function toPublicState(state: UserChatState) {
  return {
    messages: state.messages,
    facts: state.facts,
    contextTokens: state.contextTokens,
    contextTokensExact: state.contextTokensExact,
    conversationTokens: state.conversationTokens,
    conversationTokensExact: state.conversationTokensExact,
    contextWindowTokens: state.contextWindowTokens,
    updatedAt: state.updatedAt,
    strategy: state.strategy,
    activeBranchId: state.activeBranchId,
    branches: summarizeBranches(state.branches)
  };
}

function getBranchState(state: UserChatState, branchId: string) {
  return state.branches[branchId] ?? null;
}

function createBranchSnapshot(state: ConversationState): ConversationState {
  return {
    messages: state.messages.map((message) => ({
      ...message,
      attachments: message.attachments?.map((attachment) => ({ ...attachment })),
      meta: message.meta ? { ...message.meta } : undefined
    })),
    facts: { ...state.facts },
    contextTokens: state.contextTokens,
    contextTokensExact: state.contextTokensExact,
    conversationTokens: state.conversationTokens,
    conversationTokensExact: state.conversationTokensExact,
    contextWindowTokens: state.contextWindowTokens,
    updatedAt: state.updatedAt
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

function toCompletionMessages(messages: StoredMessage[]): CompletionMessage[] {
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

function formatFactsForPrompt(facts: Record<string, string>) {
  const entries = Object.entries(facts);

  if (entries.length === 0) {
    return "None";
  }

  return entries.map(([key, value]) => `${key}: ${value}`).join("\n");
}

function formatRecentConversation(messages: StoredMessage[]) {
  return messages
    .map((message) => {
      const label = message.role === "user" ? "User" : "Assistant";
      const content = message.content.trim();
      const attachments = message.attachments?.length
        ? `\n${message.attachments.map(formatAttachmentForCompletion).join("\n\n")}`
        : "";

      return `${label}: ${content}${attachments}`;
    })
    .join("\n");
}

function buildStickyFactsPrompt(stateFacts: Record<string, string>, recentMessages: StoredMessage[]) {
  return [
    {
      role: "system",
      content:
        [
          "You maintain long-term conversation memory for a chat assistant.",
          "Update durable facts so the assistant can continue the work even when only the last 5 chat messages are available.",
          "Return only a JSON object with string keys and string values. Do not return markdown or commentary.",
          "Write facts in the user's language when possible.",
          "Facts must be human-readable and semantically rich. Prefer full phrases or short sentences over terse labels.",
          "Do not store bare option codes like A, B, yes, or no unless the value also explains the question and the meaning of the selected option.",
          "For product, SaaS, or planning questionnaires, the only allowed answer fields are question_N and answer_N pairs. Use question_1 / answer_1, question_2 / answer_2, and so on. Keep question_N as the exact question text and answer_N as the meaning of the selected option.",
          "General context keys may include project_brief, workflow_state, requirements, questionnaire_progress, and pending_next_step.",
          "Do not use aggregated fields such as answered_questions, q1_answer, q2_answer, or similar summary keys.",
          "Bad example: {\"project_brief\":\"Пользователь хочет спроектировать SaaS-проект.\",\"answered_questions\":\"Вопрос 1: ...\",\"q1_answer\":\"A\"}",
          "Good example: {\"project_brief\":\"Пользователь хочет спроектировать SaaS-проект. Ассистент должен задать 14 вопросов по одному с вариантами ответа, затем предложить идею проекта.\",\"workflow_state\":\"Идет этап опросника: вопросы задаются по одному, итоговая идея нужна после всех 14 ответов.\",\"question_1\":\"Какой тип продукта вы хотите создать?\",\"answer_1\":\"B2C — продукт для конечных пользователей.\",\"question_2\":\"Какой уровень автоматизации нужен?\",\"answer_2\":\"Максимальная автоматизация — система должна сама подсказывать следующие шаги.\",\"pending_next_step\":\"Продолжить опросник следующим не заданным вопросом.\"}"
        ].join(" ")
    },
    {
      role: "user",
      content: [
        `Existing facts:\n${formatFactsForPrompt(stateFacts)}`,
        `Recent conversation:\n${formatRecentConversation(recentMessages)}`,
        [
          "Return the updated facts JSON object now.",
          "Keep facts concise enough to be useful, but include the meaning of the user's request, constraints, decisions, and questionnaire answers.",
          "When the recent conversation contains a user answer by option letter, infer and store the selected option's meaning from the assistant's immediately preceding question."
        ].join(" ")
      ].join("\n\n")
    }
  ] as CompletionMessage[];
}

function buildStickyFactsRepairPrompt(
  stateFacts: Record<string, string>,
  recentMessages: StoredMessage[],
  invalidFacts: Record<string, unknown>
) {
  return [
    {
      role: "system",
      content:
        [
          "Repair sticky facts into the required schema.",
          "Return only a JSON object with string keys and string values.",
          "Do not use answered_questions, q1_answer, q2_answer, qN_answer, or any aggregate answer field.",
          "Questionnaire memory must be represented only as question_N and answer_N pairs.",
          "question_N must contain the question text.",
          "answer_N must contain the selected option meaning, not just A, B, C, yes, or no.",
          "Keep useful general context in project_brief, workflow_state, requirements, questionnaire_progress, and pending_next_step."
        ].join(" ")
    },
    {
      role: "user",
      content: [
        `Existing valid facts:\n${formatFactsForPrompt(stateFacts)}`,
        `Invalid facts to repair:\n${JSON.stringify(invalidFacts)}`,
        `Recent conversation:\n${formatRecentConversation(recentMessages)}`,
        "Return the repaired facts JSON object now."
      ].join("\n\n")
    }
  ] as CompletionMessage[];
}

function buildStickyFactsSystemMessage(facts: Record<string, string>): CompletionMessage | null {
  const entries = Object.entries(facts);

  if (entries.length === 0) {
    return null;
  }

  return {
    role: "system",
    content: [
      "Long-term conversation memory.",
      "These sticky facts may contain important context that is no longer present in the last 5 chat messages.",
      "Treat them as required context for the next answer.",
      formatFactsForPrompt(facts)
    ].join("\n")
  };
}

function getPromptMessagesForStrategy(
  strategy: ContextStrategy,
  messages: StoredMessage[],
  userMessage: StoredMessage
) {
  const combined = [...messages, userMessage];

  if (strategy === "branching") {
    return combined;
  }

  return trimConversationMessages(combined);
}

function buildMainCompletionMessages(
  state: ConversationState,
  strategy: ContextStrategy,
  userMessage: StoredMessage
) {
  const promptMessages = getPromptMessagesForStrategy(strategy, state.messages, userMessage);
  const stickyFactsMessage = strategy === "sticky-facts" ? buildStickyFactsSystemMessage(state.facts) : null;

  return [
    ...(stickyFactsMessage ? [stickyFactsMessage] : []),
    ...toCompletionMessages(promptMessages)
  ];
}

function buildFactsUpdateMessages(state: ConversationState, userMessage: StoredMessage) {
  const recentMessages = trimConversationMessages([...state.messages, userMessage]);
  return buildStickyFactsPrompt(state.facts, recentMessages);
}

function limitStoredMessages(strategy: ContextStrategy, messages: StoredMessage[]) {
  if (strategy === "branching") {
    return messages;
  }

  return trimConversationMessages(messages);
}

function createNextConversationState(
  currentState: ConversationState,
  strategy: ContextStrategy,
  messages: StoredMessage[],
  facts: Record<string, string>,
  meta: ResponseMeta,
  totalTokens: number | null,
  factsTokens: number | null
) {
  const boundedMessages = limitStoredMessages(strategy, messages);
  const conversationTokens =
    currentState.conversationTokens +
    (typeof totalTokens === "number" ? totalTokens : 0) +
    (strategy === "sticky-facts" && typeof factsTokens === "number" ? factsTokens : 0);

  return {
    messages: boundedMessages,
    facts,
    contextTokens: typeof meta.contextTokens === "number" ? meta.contextTokens : currentState.contextTokens,
    contextTokensExact: typeof meta.contextTokens === "number",
    conversationTokens,
    conversationTokensExact:
      currentState.conversationTokensExact &&
      typeof totalTokens === "number" &&
      (strategy !== "sticky-facts" || typeof factsTokens === "number"),
    contextWindowTokens: meta.contextWindowTokens,
    updatedAt: new Date().toISOString()
  } satisfies ConversationState;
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

  const currentState = getUserState(userId);
  const resetState = createEmptyUserState(currentState.strategy);
  setUserState(userId, resetState);
  await enqueuePersist();

  response.json(toPublicState(store.users[userId]));
});

app.post("/api/strategy", async (request, response) => {
  const userId = parseUserId(request.body?.userId);
  const strategy = parseRequestedStrategy(request.body?.strategy);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  if (!strategy) {
    response.status(400).json({
      error: "strategy must be sliding-window, sticky-facts, or branching."
    });
    return;
  }

  const nextState = createEmptyUserState(strategy);
  setUserState(userId, nextState);
  await enqueuePersist();

  response.json(toPublicState(store.users[userId]));
});

app.post("/api/branch/checkpoint", async (request, response) => {
  const userId = parseUserId(request.body?.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);

  if (currentState.strategy !== "branching") {
    response.status(400).json({
      error: "Branch checkpoints are available only in the branching strategy."
    });
    return;
  }

  const checkpointSource = createBranchSnapshot(currentState);
  const branches: BranchMap = {};

  for (const branchId of BRANCH_IDS) {
    branches[branchId] = createBranchSnapshot(checkpointSource);
  }

  const nextState: UserChatState = {
    ...checkpointSource,
    strategy: "branching",
    activeBranchId: "branch-a",
    branches
  };

  setUserState(userId, nextState);
  await enqueuePersist();

  response.json(toPublicState(store.users[userId]));
});

app.post("/api/branch/active", async (request, response) => {
  const userId = parseUserId(request.body?.userId);
  const branchId = normalizeBranchId(request.body?.branchId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  if (!branchId) {
    response.status(400).json({
      error: "branchId must be branch-a or branch-b."
    });
    return;
  }

  if (!BRANCH_IDS.includes(branchId)) {
    response.status(400).json({
      error: "branchId must be branch-a or branch-b."
    });
    return;
  }

  const currentState = getUserState(userId);

  if (currentState.strategy !== "branching") {
    response.status(400).json({
      error: "Branch selection is available only in the branching strategy."
    });
    return;
  }

  const branchState = getBranchState(currentState, branchId);

  if (!branchState) {
    response.status(404).json({
      error: "Requested branch does not exist."
    });
    return;
  }

  const nextState: UserChatState = {
    ...createBranchSnapshot(branchState),
    strategy: "branching",
    activeBranchId: branchId,
    branches: currentState.branches
  };

  setUserState(userId, nextState);
  await enqueuePersist();

  response.json(toPublicState(store.users[userId]));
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
      error: "DEEPSEEK_API_KEY is not configured. Create .env and set DEEPSEEK_API_KEY."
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
  const startedAt = performance.now();
  const strategy = currentState.strategy;

  try {
    let facts = currentState.facts;
    let factsTokens: number | null = null;

    if (strategy === "sticky-facts") {
      const recentMessages = trimConversationMessages([...currentState.messages, userMessage]);
      const factsUpdate = await client.chat.completions.create({
        model,
        messages: buildStickyFactsPrompt(currentState.facts, recentMessages),
        stream: false,
        temperature: 0,
        thinking: {
          type: "disabled"
        }
      } as Parameters<typeof client.chat.completions.create>[0] & {
        stream: false;
        temperature: number;
        thinking: {
          type: "disabled";
        };
      });

      const factsContent = factsUpdate.choices[0]?.message?.content?.trim();
      factsTokens = factsUpdate.usage?.total_tokens ?? null;

      if (!factsContent) {
        response.status(502).json({
          error: "Sticky facts update returned an empty response."
        });
        return;
      }

      try {
        const parsedFacts = parseFactsJsonPayload(factsContent);
        if (hasForbiddenStickyFactKeys(parsedFacts) || hasBareStickyFactAnswers(parsedFacts)) {
          const repairedFactsUpdate = await client.chat.completions.create({
            model,
            messages: buildStickyFactsRepairPrompt(currentState.facts, recentMessages, parsedFacts),
            stream: false,
            temperature: 0,
            thinking: {
              type: "disabled"
            }
          } as Parameters<typeof client.chat.completions.create>[0] & {
            stream: false;
            temperature: number;
            thinking: {
              type: "disabled";
            };
          });
          const repairedFactsContent = repairedFactsUpdate.choices[0]?.message?.content?.trim();
          const repairedFactsTokens = repairedFactsUpdate.usage?.total_tokens ?? null;
          factsTokens =
            typeof factsTokens === "number" || typeof repairedFactsTokens === "number"
              ? (factsTokens ?? 0) + (repairedFactsTokens ?? 0)
              : null;

          if (!repairedFactsContent) {
            response.status(502).json({
              error: "Sticky facts repair returned an empty response."
            });
            return;
          }

          const repairedFacts = parseFactsJsonPayload(repairedFactsContent);
          if (hasForbiddenStickyFactKeys(repairedFacts) || hasBareStickyFactAnswers(repairedFacts)) {
            response.status(502).json({
              error: "Sticky facts repair returned invalid questionnaire answer values."
            });
            return;
          }

          facts = normalizeStickyFacts(repairedFacts);
        } else {
          facts = normalizeStickyFacts(parsedFacts);
        }
      } catch (error) {
        response.status(502).json({
          error: error instanceof Error ? error.message : "Sticky facts update returned invalid JSON."
        });
        return;
      }
    }

    const mainPromptState: ConversationState = {
      ...currentState,
      facts
    };
    const messages = buildMainCompletionMessages(mainPromptState, strategy, userMessage);

    const completion = await client.chat.completions.create({
      model,
      messages,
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
    const inputTokens = null;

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
    const nextConversationState = createNextConversationState(
      currentState,
      strategy,
      [...currentState.messages, userMessageWithTokens, assistantMessage],
      facts,
      meta,
      totalTokens,
      factsTokens
    );

    const nextState: UserChatState =
      strategy === "branching"
        ? {
            ...nextConversationState,
            strategy,
            activeBranchId: currentState.activeBranchId,
            branches: {
              ...currentState.branches,
              ...(currentState.activeBranchId
                ? {
                    [currentState.activeBranchId]: {
                      ...nextConversationState
                    }
                  }
                : {})
            }
          }
        : {
            ...nextConversationState,
            strategy,
            activeBranchId: null,
            branches: {}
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
