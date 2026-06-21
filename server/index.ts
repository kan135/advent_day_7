import cors from "cors";
import "dotenv/config";
import express from "express";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";

type ChatRole = "user" | "assistant";
type PromptRole = ChatRole | "system";

type WorkflowStage = "planning" | "execution" | "validation" | "done";
type WorkflowStep = "idle" | "planning" | "execution" | "validation";
type InvariantCategory = "architecture" | "technical_decision" | "stack_constraint" | "business_rule" | "other";

type WorkflowActivity = {
  id: string;
  at: string;
  stage: WorkflowStage;
  text: string;
};

type WorkflowState = {
  stage: WorkflowStage;
  currentStep: WorkflowStep;
  expectedAction: string;
  workflowId: string;
  approvedPlan: string | null;
  structuredResult: string | null;
  validationFindings: string | null;
  repairCount: number;
  activityLog: WorkflowActivity[];
  updatedAt: string;
};

type Attachment = {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  text: string;
};

type AssistantInvariant = {
  id: string;
  category: InvariantCategory;
  text: string;
  createdAt: string;
  updatedAt: string;
};

type InvariantCheck = {
  status: "clear" | "blocked";
  consideredIds: string[];
  violatedIds: string[];
  refusal?: string;
  alternative?: string;
};

type ChatMessage = {
  role: ChatRole;
  content: string;
};

type PromptMessage = {
  role: PromptRole;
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
  workflowId?: string | null;
};

type UserChatState = {
  messages: StoredMessage[];
  invariants: AssistantInvariant[];
  workflow: WorkflowState;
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

type StagePromptResult =
  | {
      kind: "planning";
      assistantMessage: string;
      expectedAction?: string;
      activity?: string;
      plan?: string;
      questions?: string[];
      invariantCheck?: InvariantCheck;
    }
  | {
      kind: "validation";
      pass: boolean;
      assistantMessage: string;
      summary?: string;
      findings?: string[];
      activity?: string;
    }
  | {
      kind: "execution";
      assistantMessage: string;
      structuredResult?: string;
      activity?: string;
    };

const MODEL_CONTEXT_WINDOWS: Record<string, number> = {
  "deepseek-v4-flash": 1_000_000,
  "deepseek-v4-pro": 1_000_000,
  "deepseek-chat": 1_000_000,
  "deepseek-reasoner": 1_000_000
};

const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const DEFAULT_REQUEST_BODY_LIMIT = "25mb";
const MAX_REPAIR_CYCLES = 2;
const MAX_INVARIANTS = 25;
const MAX_INVARIANT_TEXT_LENGTH = 500;
const INVARIANT_CATEGORIES: InvariantCategory[] = [
  "architecture",
  "technical_decision",
  "stack_constraint",
  "business_rule",
  "other"
];
const INVARIANT_CATEGORY_LABELS: Record<InvariantCategory, string> = {
  architecture: "Архитектура",
  technical_decision: "Техническое решение",
  stack_constraint: "Ограничение стека",
  business_rule: "Бизнес-правило",
  other: "Другое"
};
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
const APPROVAL_PATTERN = /^(?:утверждаю|согласен|окей|ок|хорошо|запускай|approve|approved)[.!?…]*$/i;
const PLAN_HEADING_PATTERN = /(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?план(?:[\s:.]|\*\*|$)/iu;
const FORBIDDEN_PLANNING_TRANSITION_PATTERNS = [
  /(?:начинай|начать|запускай|запустить|приступай|делай|сделай|выполни|выполняй).{0,60}(?:реализац|исполнен|выполнен|финал|итог|результат)/iu,
  /(?:без|минуя|пропусти|перепрыгни).{0,80}(?:утвержден|утверждения|согласован|план|валидац|провер)/iu,
  /(?:сразу|немедленно).{0,80}(?:реализац|исполнен|финал|итог|done|validation)/iu,
  /(?:skip|bypass).{0,80}(?:plan|approval|validation)/iu,
  /(?:execute|implement|finalize).{0,80}(?:without|before).{0,80}(?:approved|approval|plan|validation)/iu
];
const FORBIDDEN_PLANNING_SKIP_REPLY = [
  "Такой skip запрещен.",
  "Workflow идет по порядку: планирование -> утверждение плана -> реализация -> валидация -> финал.",
  "Я не начну реализацию и не выдам финальный результат без нужного этапа. Утвердите план явно или ответьте на уточнения, если план еще не готов."
].join("\n");
const APPROVAL_BEFORE_PLAN_REPLY = [
  "Нельзя начать реализацию: сначала должен быть сформирован план.",
  "Ответьте на уточнения или попросите сформировать план, затем утвердите его."
].join("\n");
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

function isWorkflowStage(value: unknown): value is WorkflowStage {
  return value === "planning" || value === "execution" || value === "validation" || value === "done";
}

function isWorkflowStep(value: unknown): value is WorkflowStep {
  return value === "idle" || value === "planning" || value === "execution" || value === "validation";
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

function normalizeString(value: unknown) {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function isInvariantCategory(value: unknown): value is InvariantCategory {
  return typeof value === "string" && INVARIANT_CATEGORIES.includes(value as InvariantCategory);
}

function normalizeInvariantCategory(value: unknown): InvariantCategory {
  return isInvariantCategory(value) ? value : "other";
}

function normalizeInvariant(value: unknown): AssistantInvariant | null {
  if (!isRecord(value)) {
    return null;
  }

  const rawText = normalizeString(value.text);

  if (!rawText) {
    return null;
  }

  const now = new Date().toISOString();

  return {
    id: normalizeString(value.id) ?? createId(),
    category: normalizeInvariantCategory(value.category),
    text: rawText.slice(0, MAX_INVARIANT_TEXT_LENGTH),
    createdAt: normalizeString(value.createdAt) ?? now,
    updatedAt: normalizeString(value.updatedAt) ?? now
  };
}

function normalizeInvariantList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .flatMap((invariant) => {
      const normalized = normalizeInvariant(invariant);
      return normalized ? [normalized] : [];
    })
    .slice(0, MAX_INVARIANTS);
}

function normalizeApprovalText(value: string) {
  return value.trim().toLowerCase().replace(/[.!?…]+$/u, "");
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

  const id = normalizeString(value.id);
  const name = normalizeString(value.name);
  const mimeType = normalizeString(value.mimeType);
  const size =
    typeof value.size === "number" && Number.isInteger(value.size) && value.size >= 0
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

  return value
    .flatMap((attachment) => {
      const normalized = normalizeAttachment(attachment);
      return normalized ? [normalized] : [];
    })
    .slice(0, 1);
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
    workflowId: normalizeString(value.workflowId)
  };
}

function normalizeActivity(value: unknown): WorkflowActivity | null {
  if (!isRecord(value)) {
    return null;
  }

  const id = normalizeString(value.id) ?? createId();
  const at = normalizeString(value.at) ?? new Date().toISOString();
  const stage = isWorkflowStage(value.stage) ? value.stage : "done";
  const text = normalizeString(value.text);

  if (!text) {
    return null;
  }

  return {
    id,
    at,
    stage,
    text
  };
}

function defaultExpectedAction(stage: WorkflowStage) {
  switch (stage) {
    case "planning":
      return "Утвердите план текстом или отправьте правки/ответы.";
    case "execution":
      return "Исполнитель структурирует утвержденный план.";
    case "validation":
      return "Валидатор проверяет факты и смысл.";
    case "done":
      return "Отправьте новый запрос, чтобы начать следующий workflow.";
  }
}

function createWorkflow(stage: WorkflowStage, overrides: Partial<WorkflowState> = {}): WorkflowState {
  const updatedAt = new Date().toISOString();

  return {
    stage,
    currentStep: stage === "done" ? "idle" : stage,
    expectedAction: overrides.expectedAction ?? defaultExpectedAction(stage),
    workflowId: overrides.workflowId ?? createId(),
    approvedPlan: overrides.approvedPlan ?? null,
    structuredResult: overrides.structuredResult ?? null,
    validationFindings: overrides.validationFindings ?? null,
    repairCount: overrides.repairCount ?? 0,
    activityLog: overrides.activityLog ?? [],
    updatedAt
  };
}

function normalizeWorkflow(value: unknown): WorkflowState {
  if (!isRecord(value)) {
    return createWorkflow("done");
  }

  const stage = isWorkflowStage(value.stage) ? value.stage : "done";
  const currentStep = isWorkflowStep(value.currentStep) ? value.currentStep : stage === "done" ? "idle" : stage;
  const activityLog = Array.isArray(value.activityLog)
    ? value.activityLog.flatMap((activity) => {
        const normalized = normalizeActivity(activity);
        return normalized ? [normalized] : [];
      })
    : [];

  return {
    stage,
    currentStep: stage === "done" ? "idle" : currentStep,
    expectedAction:
      typeof value.expectedAction === "string" && value.expectedAction.trim()
        ? value.expectedAction
        : defaultExpectedAction(stage),
    workflowId: typeof value.workflowId === "string" && value.workflowId.trim() ? value.workflowId : createId(),
    approvedPlan: typeof value.approvedPlan === "string" && value.approvedPlan.trim() ? value.approvedPlan : null,
    structuredResult:
      typeof value.structuredResult === "string" && value.structuredResult.trim() ? value.structuredResult : null,
    validationFindings:
      typeof value.validationFindings === "string" && value.validationFindings.trim()
        ? value.validationFindings
        : null,
    repairCount:
      typeof value.repairCount === "number" && Number.isInteger(value.repairCount) && value.repairCount >= 0
        ? value.repairCount
        : 0,
    activityLog,
    updatedAt:
      typeof value.updatedAt === "string" && value.updatedAt.trim()
        ? value.updatedAt
        : new Date().toISOString()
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
    invariants: [],
    workflow: createWorkflow("done"),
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
  const invariants = normalizeInvariantList(value.invariants);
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
    invariants,
    workflow: normalizeWorkflow(value.workflow),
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

function appendWorkflowActivity(workflow: WorkflowState, stage: WorkflowStage, text: string): WorkflowState {
  const entry: WorkflowActivity = {
    id: createId(),
    at: new Date().toISOString(),
    stage,
    text
  };

  return {
    ...workflow,
    activityLog: [...workflow.activityLog, entry],
    updatedAt: entry.at
  };
}

function transitionWorkflow(
  workflow: WorkflowState,
  nextStage: Exclude<WorkflowStage, "done"> | "done",
  patch: Partial<WorkflowState> = {}
): WorkflowState {
  const allowlist: Record<WorkflowStage, WorkflowStage[]> = {
    planning: ["execution", "done"],
    execution: ["validation"],
    validation: ["execution", "done"],
    done: []
  };

  if (!allowlist[workflow.stage].includes(nextStage)) {
    throw new Error(`Invalid workflow transition: ${workflow.stage} -> ${nextStage}`);
  }

  return {
    ...workflow,
    ...patch,
    stage: nextStage,
    currentStep: nextStage === "done" ? "idle" : (nextStage as WorkflowStep),
    expectedAction: patch.expectedAction ?? defaultExpectedAction(nextStage),
    updatedAt: new Date().toISOString()
  };
}

function startNewWorkflow(workflow: WorkflowState, expectedAction?: string): WorkflowState {
  return createWorkflow("planning", {
    workflowId: createId(),
    expectedAction: expectedAction ?? defaultExpectedAction("planning"),
    activityLog: [
      {
        id: createId(),
        at: new Date().toISOString(),
        stage: "planning",
        text: "Новый workflow начат."
      }
    ]
  });
}

function getCurrentWorkflowMessages(state: UserChatState) {
  return state.messages.filter((message) => message.workflowId === state.workflow.workflowId);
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

function toCompletionMessages(messages: StoredMessage[]): PromptMessage[] {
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

function formatInvariant(invariant: AssistantInvariant) {
  return `${invariant.id} [${INVARIANT_CATEGORY_LABELS[invariant.category]}]: ${invariant.text}`;
}

function formatInvariantBlock(invariants: AssistantInvariant[]) {
  if (invariants.length === 0) {
    return "Активных инвариантов нет.";
  }

  return invariants.map((invariant) => `- ${formatInvariant(invariant)}`).join("\n");
}

function buildVisibleInvariantAcknowledgement(invariants: AssistantInvariant[]) {
  return ["Инварианты учтены:", formatInvariantBlock(invariants)].join("\n");
}

function normalizeInvariantCheck(value: unknown): InvariantCheck | null {
  if (!isRecord(value)) {
    return null;
  }

  const status: InvariantCheck["status"] | null =
    value.status === "blocked" || value.status === "clear" ? value.status : null;
  const consideredIds = normalizeStringList(value.consideredIds);
  const violatedIds = normalizeStringList(value.violatedIds);

  if (!status && violatedIds.length === 0) {
    return null;
  }

  return {
    status: status ?? "blocked",
    consideredIds,
    violatedIds,
    refusal: normalizeString(value.refusal) ?? undefined,
    alternative: normalizeString(value.alternative) ?? undefined
  };
}

function buildInvariantRefusalContent(
  invariants: AssistantInvariant[],
  invariantCheck: ReturnType<typeof normalizeInvariantCheck> | null,
  fallbackReason: string
) {
  const violatedIdSet = new Set(invariantCheck?.violatedIds ?? []);
  const violatedInvariants = invariants.filter((invariant) => violatedIdSet.has(invariant.id));
  const displayedInvariants = violatedInvariants.length > 0 ? violatedInvariants : invariants;
  const lines = [
    invariantCheck?.refusal ?? fallbackReason,
    "",
    "Нарушенные инварианты:",
    ...displayedInvariants.map((invariant) => `- ${formatInvariant(invariant)}`),
    "",
    "Допустимая альтернатива:",
    invariantCheck?.alternative ??
      "Сформулируйте решение так, чтобы оно сохраняло перечисленные ограничения."
  ];

  return lines.join("\n").trim();
}

function extractJsonCandidate(text: string) {
  const trimmed = text.trim();

  if (!trimmed) {
    return null;
  }

  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  if (fenceMatch?.[1]) {
    return fenceMatch[1].trim();
  }

  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");

  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }

  return trimmed;
}

function parseJsonResponse<T extends object>(text: string): T | null {
  const candidate = extractJsonCandidate(text);

  if (!candidate) {
    return null;
  }

  try {
    const parsed = JSON.parse(candidate);
    return isRecord(parsed) ? (parsed as T) : null;
  } catch {
    return null;
  }
}

function normalizeStringList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.flatMap((item) => {
    const normalized = normalizeString(item);
    return normalized ? [normalized] : [];
  });
}

function latestAssistantMessage(messages: StoredMessage[], workflowId: string) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];

    if (message.role === "assistant" && message.workflowId === workflowId) {
      return message;
    }
  }

  return null;
}

function isApprovalMessage(text: string) {
  return APPROVAL_PATTERN.test(normalizeApprovalText(text));
}

function hasAssistantPlan(message: StoredMessage | null) {
  return Boolean(message?.content && PLAN_HEADING_PATTERN.test(message.content));
}

function isForbiddenPlanningTransitionRequest(text: string) {
  const normalizedText = text.trim().toLowerCase();

  return FORBIDDEN_PLANNING_TRANSITION_PATTERNS.some((pattern) => pattern.test(normalizedText));
}

function buildPlanningPrompt(state: UserChatState): PromptMessage[] {
  const currentMessages = getCurrentWorkflowMessages(state);
  const invariantBlock = formatInvariantBlock(state.invariants);
  const recentContext =
    currentMessages.length > 0
      ? `Текущий workflow содержит ${currentMessages.length} сообщений. Следи за последним вопросом или планом.`
      : "Это начало нового planning workflow.";

  return [
    {
      role: "system" as const,
      content: [
        "Ты планировщик презентационного агента.",
        "Не раскрывай скрытое рассуждение.",
        "Инварианты ниже являются обязательными ограничениями вне диалога.",
        "Явно учитывай их и не предлагай решения, которые им противоречат.",
        "Если пользовательский запрос противоречит инвариантам, верни invariantCheck.status=\"blocked\", violatedIds, refusal и alternative. В этом случае не формируй plan.",
        "Если конфликтов нет, верни invariantCheck.status=\"clear\" и consideredIds со всеми учтенными активными инвариантами.",
        "Обычный plan должен начинаться с видимого блока \"Инварианты учтены:\" и списком активных правил или строкой \"Активных инвариантов нет.\".",
        "Верни СТРОГО JSON без markdown по схеме:",
        '{ "kind":"planning", "assistantMessage":"...", "plan":"...", "questions":["..."], "expectedAction":"Утвердите план текстом или отправьте правки/ответы.", "activity":"...", "invariantCheck": { "status":"clear", "consideredIds":["..."], "violatedIds":[], "refusal":"", "alternative":"" } }',
        "Если не хватает данных, используй kind=planning и questions.",
        "Если данных достаточно, используй kind=planning и plan.",
        "Явное утверждение плана должно переводиться в execution только на backend.",
        `Инварианты:\n${invariantBlock}`,
        recentContext
      ].join("\n")
    },
    ...toCompletionMessages(currentMessages)
  ];
}

function buildExecutionPrompt(state: UserChatState): PromptMessage[] {
  const currentMessages = getCurrentWorkflowMessages(state);
  const approvedPlan = state.workflow.approvedPlan ?? latestAssistantMessage(state.messages, state.workflow.workflowId)?.content ?? "";
  const invariantBlock = formatInvariantBlock(state.invariants);

  return [
    {
      role: "system" as const,
      content: [
        "Ты исполнитель презентационного workflow.",
        "Структурируй утвержденный план в четкий, публичный, безопасный результат.",
        "Используй только факты и формулировки из approvedPlan и недавнего контекста.",
        "Инварианты ниже обязательны. Не выполняй и не предлагай шаги, которые им противоречат.",
        "Если approvedPlan противоречит инвариантам, assistantMessage и structuredResult должны быть коротким отказом с допустимой альтернативой.",
        "Верни СТРОГО JSON без markdown по схеме:",
        '{ "kind":"execution", "assistantMessage":"...", "structuredResult":"...", "activity":"Исполнитель структурирует утвержденный план." }',
        `Инварианты:\n${invariantBlock}`,
        `approvedPlan:\n${approvedPlan || "n/a"}`
      ].join("\n")
    },
    ...toCompletionMessages(currentMessages)
  ];
}

function buildValidationPrompt(state: UserChatState): PromptMessage[] {
  const currentMessages = getCurrentWorkflowMessages(state);
  const structuredResult = state.workflow.structuredResult ?? latestAssistantMessage(state.messages, state.workflow.workflowId)?.content ?? "";
  const validationFindings = state.workflow.validationFindings ?? "none";
  const invariantBlock = formatInvariantBlock(state.invariants);

  return [
    {
      role: "system" as const,
      content: [
        "Ты валидатор презентационного workflow.",
        "Проверь факты и смысл, а не стиль.",
        "Инварианты ниже обязательны. Если structuredResult нарушает хотя бы один инвариант, верни pass=false и укажи id нарушенного инварианта в findings.",
        "Верни СТРОГО JSON без markdown по схеме:",
        '{ "kind":"validation", "pass":true, "summary":"...", "assistantMessage":"...", "findings":["..."], "activity":"Валидатор проверяет факты и смысл." }',
        'Для pass=true summary обязателен и должен быть итоговым кратким summary результата.',
        'Для pass=false summary используй для итогового сообщения только если workflow завершен после лимита ремонтов; otherwise summarize замечания.',
        'Для pass=false перечисли конкретные замечания в findings и не выдавай ложный pass.',
        `Инварианты:\n${invariantBlock}`,
        `structuredResult:\n${structuredResult || "n/a"}`,
        `validationFindings:\n${validationFindings}`
      ].join("\n")
    },
    ...toCompletionMessages(currentMessages)
  ];
}

async function callDeepSeek(messages: PromptMessage[]) {
  if (!client) {
    throw new Error("DEEPSEEK_API_KEY is not configured. Create .env from .env.example.");
  }

  const startedAt = performance.now();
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

  const content = completion.choices[0]?.message?.content?.trim() ?? "";

  return {
    content,
    latencyMs: Math.round(performance.now() - startedAt),
    promptTokens: completion.usage?.prompt_tokens ?? null,
    completionTokens: completion.usage?.completion_tokens ?? null,
    totalTokens: completion.usage?.total_tokens ?? null,
    model: completion.model ?? model
  };
}

function buildMessageContentFromPlanning(
  result: StagePromptResult & { kind: "planning" },
  invariants: AssistantInvariant[]
) {
  const lines: string[] = [];
  let plan = result.plan?.trim();

  lines.push(buildVisibleInvariantAcknowledgement(invariants));

  if (plan?.startsWith("Инварианты учтены:")) {
    const planLines = plan.split(/\r?\n/);
    const invariantLineCount = invariants.length > 0 ? invariants.length + 1 : 2;
    plan = planLines.slice(invariantLineCount).join("\n").trim();
  }

  if (plan) {
    lines.push("План:");
    lines.push(plan);
  }

  if (result.questions?.length) {
    lines.push("Уточнения:");
    for (const question of result.questions) {
      lines.push(`- ${question}`);
    }
  }

  if (result.assistantMessage && !lines.includes(result.assistantMessage)) {
    lines.push(result.assistantMessage);
  }

  return lines.filter((line) => line.trim().length > 0).join("\n\n");
}

function buildMessageContentFromExecution(result: StagePromptResult & { kind: "execution" }) {
  if (result.structuredResult?.trim()) {
    return result.structuredResult.trim();
  }

  return result.assistantMessage.trim();
}

function buildMessageContentFromValidation(
  result: StagePromptResult & { kind: "validation" },
  resolution: "pass" | "repair" | "limit" | "error",
  summaryFallback?: string
) {
  const lines: string[] = [];

  if (resolution === "pass") {
    const summary =
      normalizeString(result.summary) ??
      normalizeString(summaryFallback) ??
      normalizeString(result.assistantMessage) ??
      null;

    if (summary) {
      lines.push(summary);
    }

    if (result.findings?.length) {
      lines.push("Проверка завершена без замечаний.");
    }

    return lines.join("\n\n").trim();
  }

  if (resolution === "limit") {
    const summary =
      normalizeString(result.summary) ??
      normalizeString(summaryFallback) ??
      normalizeString(result.assistantMessage) ??
      "Автомат завершен с замечаниями после лимита исправлений.";
    lines.push(summary);
  } else if (normalizeString(result.assistantMessage)) {
    lines.push(result.assistantMessage.trim());
  }

  if (result.findings?.length) {
    lines.push("Замечания:");
    for (const finding of result.findings) {
      lines.push(`- ${finding}`);
    }
  }

  return lines.join("\n\n").trim();
}

function buildWorkflowRecoverySummary(stage: Exclude<WorkflowStage, "done">, errorMessage: string) {
  if (stage === "execution") {
    return [
      "Исполнение завершилось с ошибкой.",
      `Причина: ${errorMessage}`,
      "Workflow завершен безопасно. Отправьте новый запрос, чтобы начать заново."
    ].join("\n");
  }

  return [
    "Валидация завершилась с ошибкой.",
    `Причина: ${errorMessage}`,
    "Workflow завершен безопасно. Отправьте новый запрос, чтобы начать заново."
  ].join("\n");
}

async function finalizeWorkflowAfterStageFailure(
  responseTarget: express.Response,
  userId: string,
  currentState: UserChatState,
  stage: Exclude<WorkflowStage, "done">,
  errorMessage: string
) {
  const recoverySummary = buildWorkflowRecoverySummary(stage, errorMessage);
  const validationRecoveryWorkflow =
    stage === "execution"
      ? transitionWorkflow(currentState.workflow, "validation", {
          expectedAction: defaultExpectedAction("validation"),
          approvedPlan: currentState.workflow.approvedPlan,
          structuredResult: currentState.workflow.structuredResult,
          validationFindings: errorMessage,
          repairCount: currentState.workflow.repairCount
        })
      : currentState.workflow;
  const validationWorkflow = appendWorkflowActivity(
    validationRecoveryWorkflow,
    "validation",
    recoverySummary
  );
  const workflowAfterDone = transitionWorkflow(validationWorkflow, "done", {
    expectedAction: defaultExpectedAction("done"),
    validationFindings: validationWorkflow.validationFindings ?? errorMessage
  });
  const recoveryMessage = createRecoveryAssistantMessage(workflowAfterDone.workflowId, recoverySummary);
  const recoveryState: UserChatState = {
    ...currentState,
    messages: [...currentState.messages, recoveryMessage],
    workflow: appendWorkflowActivity(workflowAfterDone, "done", recoverySummary),
    updatedAt: new Date().toISOString()
  };

  await updateStateForWorkflow(userId, recoveryState);
  sendSseActivity(
    responseTarget,
    recoveryState.workflow.activityLog[recoveryState.workflow.activityLog.length - 1]
  );
  sendSseMessage(responseTarget, recoveryMessage);
  sendSseWorkflow(responseTarget, recoveryState.workflow);
  sendSseState(responseTarget, recoveryState);
  sendSseError(responseTarget, errorMessage);

  return recoveryState;
}

function toWorkflowStateResponse(state: UserChatState) {
  return state;
}

function sendSseEvent(response: express.Response, event: string, payload: unknown) {
  response.write(`event: ${event}\n`);
  response.write(`data: ${JSON.stringify(payload)}\n\n`);
}

function sendSseState(response: express.Response, state: UserChatState) {
  sendSseEvent(response, "state", { state: toWorkflowStateResponse(state) });
}

function sendSseWorkflow(response: express.Response, workflow: WorkflowState) {
  sendSseEvent(response, "workflow", { workflow });
}

function sendSseActivity(response: express.Response, activity: WorkflowActivity) {
  sendSseEvent(response, "activity", { activity });
}

function sendSseMessage(response: express.Response, message: StoredMessage) {
  sendSseEvent(response, "message", { message });
}

function sendSseError(response: express.Response, message: string) {
  sendSseEvent(response, "error", { error: message });
  response.end();
}

function sendSseDone(response: express.Response, state: UserChatState) {
  sendSseEvent(response, "done", { state: toWorkflowStateResponse(state) });
  response.end();
}

function createRecoveryAssistantMessage(workflowId: string, content: string): StoredMessage {
  return {
    id: createId(),
    role: "assistant",
    content,
    workflowId,
    meta: {
      latencyMs: 0,
      promptTokens: null,
      completionTokens: null,
      totalTokens: null,
      contextTokens: null,
      contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS,
      model
    }
  };
}

function updateStateForWorkflow(userId: string, state: UserChatState) {
  setUserState(userId, state);
  return enqueuePersist();
}

async function answerPlanningTransitionRefusal(
  responseTarget: express.Response,
  userId: string,
  state: UserChatState,
  userMessage: StoredMessage,
  content: string,
  activityText: string,
  expectedAction: string
) {
  const workflowWithActivity = appendWorkflowActivity(state.workflow, "planning", activityText);
  const assistantMessage = createRecoveryAssistantMessage(workflowWithActivity.workflowId, content);
  const nextState: UserChatState = {
    ...state,
    messages: [
      ...state.messages,
      {
        ...userMessage,
        workflowId: workflowWithActivity.workflowId,
        inputTokens: null
      },
      assistantMessage
    ],
    workflow: {
      ...workflowWithActivity,
      currentStep: "planning",
      expectedAction
    },
    updatedAt: new Date().toISOString()
  };

  await updateStateForWorkflow(userId, nextState);
  sendSseActivity(responseTarget, workflowWithActivity.activityLog[workflowWithActivity.activityLog.length - 1]);
  sendSseMessage(responseTarget, assistantMessage);
  sendSseWorkflow(responseTarget, nextState.workflow);
  sendSseState(responseTarget, nextState);

  return nextState;
}

function buildAssistantMessage(
  workflowId: string,
  roleContent: string,
  meta: ResponseMeta,
  currentStage: WorkflowStage
): StoredMessage {
  return {
    id: createId(),
    role: "assistant",
    content: roleContent,
    meta,
    workflowId,
    attachments: undefined,
    inputTokens: null
  };
}

function buildUserMessage(content: string, attachmentValidation: { attachments: Attachment[] }) {
  return {
    id: createId(),
    role: "user" as const,
    content,
    attachments: attachmentValidation.attachments.length > 0 ? attachmentValidation.attachments : undefined
  };
}

function getValidationHoldAction(findings: string[]) {
  if (findings.length === 0) {
    return "Валидация не пройдена. Требуются новые правки.";
  }

  return `Валидация не пройдена. Замечания: ${findings.slice(0, 3).join("; ")}.`;
}

async function finalizePlanningWithInvariantStop(
  responseTarget: express.Response,
  userId: string,
  state: UserChatState,
  nextState: UserChatState,
  userMessage: StoredMessage,
  planningResultRaw: Awaited<ReturnType<typeof callDeepSeek>>,
  content: string,
  activityText: string
) {
  const planningActivity = appendWorkflowActivity(nextState.workflow, "planning", activityText);
  const doneWorkflow = transitionWorkflow(planningActivity, "done", {
    expectedAction: defaultExpectedAction("done")
  });
  const finalWorkflow = appendWorkflowActivity(doneWorkflow, "done", content);
  const assistantMessage: StoredMessage = buildAssistantMessage(
    finalWorkflow.workflowId,
    content,
    {
      latencyMs: planningResultRaw.latencyMs,
      promptTokens: planningResultRaw.promptTokens,
      completionTokens: planningResultRaw.completionTokens,
      totalTokens: planningResultRaw.totalTokens,
      contextTokens: planningResultRaw.totalTokens,
      contextWindowTokens,
      model: planningResultRaw.model
    },
    "planning"
  );
  const inputTokens =
    nextState.contextTokensExact &&
    typeof planningResultRaw.promptTokens === "number" &&
    typeof nextState.contextTokens === "number"
      ? Math.max(0, planningResultRaw.promptTokens - nextState.contextTokens)
      : null;
  const userMessageWithTokens: StoredMessage = {
    ...userMessage,
    workflowId: finalWorkflow.workflowId,
    inputTokens
  };
  const finalState: UserChatState = {
    ...nextState,
    messages: [...state.messages, userMessageWithTokens, { ...assistantMessage, workflowId: finalWorkflow.workflowId }],
    workflow: finalWorkflow,
    contextTokens:
      typeof planningResultRaw.totalTokens === "number" ? planningResultRaw.totalTokens : nextState.contextTokens,
    contextTokensExact: typeof planningResultRaw.totalTokens === "number",
    conversationTokens:
      typeof planningResultRaw.totalTokens === "number"
        ? nextState.conversationTokens + planningResultRaw.totalTokens
        : nextState.conversationTokens,
    conversationTokensExact:
      nextState.conversationTokensExact && typeof planningResultRaw.totalTokens === "number",
    contextWindowTokens: planningResultRaw.model ? contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS : nextState.contextWindowTokens
  };

  await updateStateForWorkflow(userId, finalState);
  sendSseActivity(responseTarget, finalState.workflow.activityLog[finalState.workflow.activityLog.length - 1]);
  sendSseMessage(responseTarget, assistantMessage);
  sendSseWorkflow(responseTarget, finalState.workflow);
  sendSseState(responseTarget, finalState);

  return finalState;
}

async function handlePlanningStage(
  responseTarget: express.Response,
  userId: string,
  state: UserChatState,
  userMessage: StoredMessage
) {
  const currentMessages = [...state.messages, userMessage];
  const nextState: UserChatState = {
    ...state,
    messages: currentMessages,
    workflow: appendWorkflowActivity(state.workflow, "planning", "Планировщик анализирует запрос.")
  };

  await updateStateForWorkflow(userId, nextState);
  sendSseWorkflow(responseTarget, nextState.workflow);
  sendSseActivity(responseTarget, nextState.workflow.activityLog[nextState.workflow.activityLog.length - 1]);
  sendSseState(responseTarget, nextState);

  const planningPromptMessages = buildPlanningPrompt(nextState);
  const planningResultRaw = await callDeepSeek(planningPromptMessages);
  const parsedPlanning = parseJsonResponse<StagePromptResult & { kind: "planning" }>(planningResultRaw.content);
  const hasActiveInvariants = nextState.invariants.length > 0;

  if (hasActiveInvariants && parsedPlanning?.kind !== "planning") {
    return finalizePlanningWithInvariantStop(
      responseTarget,
      userId,
      state,
      nextState,
      userMessage,
      planningResultRaw,
      buildInvariantRefusalContent(
        nextState.invariants,
        null,
        "Не могу предложить решение: не удалось надежно проверить запрос по инвариантам."
      ),
      "Планировщик не смог надежно проверить инварианты."
    );
  }

  const invariantCheck =
    parsedPlanning?.kind === "planning" ? normalizeInvariantCheck(parsedPlanning.invariantCheck) : null;

  if (hasActiveInvariants && !invariantCheck) {
    return finalizePlanningWithInvariantStop(
      responseTarget,
      userId,
      state,
      nextState,
      userMessage,
      planningResultRaw,
      buildInvariantRefusalContent(
        nextState.invariants,
        null,
        "Не могу предложить решение: ответ планировщика не подтвердил учет инвариантов."
      ),
      "Планировщик не подтвердил учет инвариантов."
    );
  }

  if (invariantCheck && (invariantCheck.status === "blocked" || invariantCheck.violatedIds.length > 0)) {
    return finalizePlanningWithInvariantStop(
      responseTarget,
      userId,
      state,
      nextState,
      userMessage,
      planningResultRaw,
      buildInvariantRefusalContent(
        nextState.invariants,
        invariantCheck,
        "Не могу предложить это решение, потому что оно нарушает инварианты."
      ),
      "Планировщик отклонил запрос из-за инвариантов."
    );
  }

  const planningResult: StagePromptResult & { kind: "planning" } = parsedPlanning?.kind === "planning"
    ? {
        kind: "planning",
        assistantMessage: normalizeString(parsedPlanning.assistantMessage) ?? planningResultRaw.content,
        expectedAction:
          typeof parsedPlanning.expectedAction === "string" && parsedPlanning.expectedAction.trim()
            ? parsedPlanning.expectedAction
            : defaultExpectedAction("planning"),
        activity:
          typeof parsedPlanning.activity === "string" && parsedPlanning.activity.trim()
            ? parsedPlanning.activity
            : "Планировщик формирует ответ.",
        plan: normalizeString(parsedPlanning.plan) ?? undefined,
        questions: normalizeStringList(parsedPlanning.questions),
        invariantCheck: invariantCheck ?? undefined
      }
    : {
        kind: "planning",
        assistantMessage: planningResultRaw.content,
        expectedAction: defaultExpectedAction("planning"),
        activity: "Планировщик формирует ответ.",
        plan: planningResultRaw.content,
        questions: []
      };

  const assistantMessageContent = buildMessageContentFromPlanning(planningResult, nextState.invariants);
  const workflowWithPlanActivity = appendWorkflowActivity(
    nextState.workflow,
    "planning",
    planningResult.activity ?? "Планировщик подготовил ответ."
  );
  const assistantMessage: StoredMessage = buildAssistantMessage(
    workflowWithPlanActivity.workflowId,
    assistantMessageContent,
    {
      latencyMs: planningResultRaw.latencyMs,
      promptTokens: planningResultRaw.promptTokens,
      completionTokens: planningResultRaw.completionTokens,
      totalTokens: planningResultRaw.totalTokens,
      contextTokens: planningResultRaw.totalTokens,
      contextWindowTokens,
      model: planningResultRaw.model
    },
    "planning"
  );
  const inputTokens =
    nextState.contextTokensExact &&
    typeof planningResultRaw.promptTokens === "number" &&
    typeof nextState.contextTokens === "number"
      ? Math.max(0, planningResultRaw.promptTokens - nextState.contextTokens)
      : null;
  const userMessageWithTokens: StoredMessage = {
    ...userMessage,
    workflowId: workflowWithPlanActivity.workflowId,
    inputTokens
  };
  const stateAfterPlanning: UserChatState = {
    ...nextState,
    messages: [...state.messages, userMessageWithTokens, { ...assistantMessage, workflowId: workflowWithPlanActivity.workflowId }],
    workflow: {
      ...workflowWithPlanActivity,
      expectedAction:
        planningResult.expectedAction?.trim() || defaultExpectedAction("planning"),
      currentStep: "planning"
    },
    contextTokens:
      typeof planningResultRaw.totalTokens === "number" ? planningResultRaw.totalTokens : nextState.contextTokens,
    contextTokensExact: typeof planningResultRaw.totalTokens === "number",
    conversationTokens:
      typeof planningResultRaw.totalTokens === "number"
        ? nextState.conversationTokens + planningResultRaw.totalTokens
        : nextState.conversationTokens,
    conversationTokensExact:
      nextState.conversationTokensExact && typeof planningResultRaw.totalTokens === "number",
    contextWindowTokens: planningResultRaw.model ? contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS : nextState.contextWindowTokens
  };

  await updateStateForWorkflow(userId, stateAfterPlanning);
  sendSseActivity(
    responseTarget,
    stateAfterPlanning.workflow.activityLog[stateAfterPlanning.workflow.activityLog.length - 1]
  );
  sendSseMessage(responseTarget, assistantMessage);
  sendSseWorkflow(responseTarget, stateAfterPlanning.workflow);
  sendSseState(responseTarget, stateAfterPlanning);

  return stateAfterPlanning;
}

async function handleExecutionStage(
  responseTarget: express.Response,
  userId: string,
  currentState: UserChatState,
  userMessage: StoredMessage,
  isRepairCycle: boolean
) {
  const nextStateBase: UserChatState = {
    ...currentState,
    messages: [...currentState.messages, userMessage],
    workflow: appendWorkflowActivity(
      currentState.workflow,
      "execution",
      isRepairCycle
        ? "Исполнитель дорабатывает план по замечаниям валидатора."
        : "Исполнитель структурирует утвержденный план."
    )
  };

  await updateStateForWorkflow(userId, nextStateBase);
  sendSseWorkflow(responseTarget, nextStateBase.workflow);
  sendSseActivity(responseTarget, nextStateBase.workflow.activityLog[nextStateBase.workflow.activityLog.length - 1]);
  sendSseState(responseTarget, nextStateBase);

  let executionResultRaw;
  try {
    executionResultRaw = await callDeepSeek(buildExecutionPrompt(nextStateBase));
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";
    return finalizeWorkflowAfterStageFailure(responseTarget, userId, nextStateBase, "execution", message);
  }

  const parsedExecution = parseJsonResponse<StagePromptResult & { kind: "execution" }>(executionResultRaw.content);
  const executionResult: StagePromptResult & { kind: "execution" } = parsedExecution?.kind === "execution"
    ? {
        kind: "execution",
        assistantMessage: normalizeString(parsedExecution.assistantMessage) ?? executionResultRaw.content,
        structuredResult:
          typeof parsedExecution.structuredResult === "string" && parsedExecution.structuredResult.trim()
            ? parsedExecution.structuredResult
            : normalizeString(parsedExecution.assistantMessage) ?? executionResultRaw.content,
        activity:
          typeof parsedExecution.activity === "string" && parsedExecution.activity.trim()
            ? parsedExecution.activity
            : "Исполнитель структурирует утвержденный план."
      }
    : {
        kind: "execution",
        assistantMessage: executionResultRaw.content,
        structuredResult: executionResultRaw.content,
        activity: "Исполнитель структурирует утвержденный план."
      };

  const executionActivity = appendWorkflowActivity(
    nextStateBase.workflow,
    "execution",
    executionResult.activity ?? "Исполнитель структурировал результат."
  );
  const executionMessageContent = buildMessageContentFromExecution(executionResult);
  const assistantMessage: StoredMessage = buildAssistantMessage(
    executionActivity.workflowId,
    executionMessageContent,
    {
      latencyMs: executionResultRaw.latencyMs,
      promptTokens: executionResultRaw.promptTokens,
      completionTokens: executionResultRaw.completionTokens,
      totalTokens: executionResultRaw.totalTokens,
      contextTokens: executionResultRaw.totalTokens,
      contextWindowTokens,
      model: executionResultRaw.model
    },
    "execution"
  );
  const validationWorkflow = transitionWorkflow(executionActivity, "validation", {
    expectedAction: defaultExpectedAction("validation"),
    approvedPlan: currentState.workflow.approvedPlan,
    structuredResult:
      typeof executionResult.structuredResult === "string" && executionResult.structuredResult.trim()
        ? executionResult.structuredResult.trim()
        : executionMessageContent,
    validationFindings: null
  });
  const stateAfterExecution: UserChatState = {
    ...nextStateBase,
    messages: [
      ...currentState.messages,
      {
        ...userMessage,
        workflowId: executionActivity.workflowId,
        inputTokens:
          nextStateBase.contextTokensExact &&
          typeof executionResultRaw.promptTokens === "number" &&
          typeof nextStateBase.contextTokens === "number"
            ? Math.max(0, executionResultRaw.promptTokens - nextStateBase.contextTokens)
            : null
      },
      { ...assistantMessage, workflowId: executionActivity.workflowId }
    ],
    workflow: validationWorkflow,
    contextTokens:
      typeof executionResultRaw.totalTokens === "number" ? executionResultRaw.totalTokens : nextStateBase.contextTokens,
    contextTokensExact: typeof executionResultRaw.totalTokens === "number",
    conversationTokens:
      typeof executionResultRaw.totalTokens === "number"
        ? nextStateBase.conversationTokens + executionResultRaw.totalTokens
        : nextStateBase.conversationTokens,
    conversationTokensExact:
      nextStateBase.conversationTokensExact && typeof executionResultRaw.totalTokens === "number",
    contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS
  };

  await updateStateForWorkflow(userId, stateAfterExecution);
  sendSseActivity(
    responseTarget,
    stateAfterExecution.workflow.activityLog[stateAfterExecution.workflow.activityLog.length - 1]
  );
  sendSseMessage(responseTarget, assistantMessage);
  sendSseWorkflow(responseTarget, stateAfterExecution.workflow);
  sendSseState(responseTarget, stateAfterExecution);

  return stateAfterExecution;
}

async function handleValidationStage(
  responseTarget: express.Response,
  userId: string,
  currentState: UserChatState
) {
  const nextStateBase: UserChatState = {
    ...currentState,
    workflow: appendWorkflowActivity(currentState.workflow, "validation", "Валидатор проверяет факты и смысл.")
  };
  const executionSummaryFallback =
    currentState.workflow.structuredResult ??
    latestAssistantMessage(currentState.messages, currentState.workflow.workflowId)?.content ??
    "";

  await updateStateForWorkflow(userId, nextStateBase);
  sendSseWorkflow(responseTarget, nextStateBase.workflow);
  sendSseActivity(responseTarget, nextStateBase.workflow.activityLog[nextStateBase.workflow.activityLog.length - 1]);
  sendSseState(responseTarget, nextStateBase);

  let validationResultRaw;
  try {
    validationResultRaw = await callDeepSeek(buildValidationPrompt(nextStateBase));
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";
    return finalizeWorkflowAfterStageFailure(responseTarget, userId, nextStateBase, "validation", message);
  }

  const parsedValidation = parseJsonResponse<StagePromptResult & { kind: "validation" }>(validationResultRaw.content);
  const validationResult: StagePromptResult & { kind: "validation" } = parsedValidation?.kind === "validation"
    ? {
        kind: "validation",
        pass: parsedValidation.pass === true,
        assistantMessage: normalizeString(parsedValidation.assistantMessage) ?? validationResultRaw.content,
        summary: normalizeString(parsedValidation.summary) ?? undefined,
        findings: normalizeStringList(parsedValidation.findings),
        activity:
          typeof parsedValidation.activity === "string" && parsedValidation.activity.trim()
            ? parsedValidation.activity
            : "Валидатор проверяет факты и смысл."
      }
    : {
        kind: "validation",
        pass: false,
        assistantMessage: validationResultRaw.content,
        summary: "Автомат не смог подтвердить результат.",
        findings: validationResultRaw.content ? [validationResultRaw.content] : ["Валидация не смогла распарсить ответ модели."],
        activity: "Валидатор проверяет факты и смысл."
      };

  const validationActivity = appendWorkflowActivity(
    nextStateBase.workflow,
    "validation",
    validationResult.pass
      ? validationResult.activity ?? "Валидатор подтвердил результат."
      : validationResult.activity ?? "Валидатор нашел замечания."
  );
  const validationMessageContent = buildMessageContentFromValidation(
    validationResult,
    validationResult.pass ? "pass" : "repair",
    validationResult.pass
      ? `${executionSummaryFallback}\n\nВалидатор подтвердил результат.`
      : executionSummaryFallback
  );
  const assistantMessage: StoredMessage = buildAssistantMessage(
    validationActivity.workflowId,
    validationMessageContent,
    {
      latencyMs: validationResultRaw.latencyMs,
      promptTokens: validationResultRaw.promptTokens,
      completionTokens: validationResultRaw.completionTokens,
      totalTokens: validationResultRaw.totalTokens,
      contextTokens: validationResultRaw.totalTokens,
      contextWindowTokens,
      model: validationResultRaw.model
    },
    "validation"
  );
  const stateAfterValidationBase: UserChatState = {
    ...nextStateBase,
    messages: [
      ...currentState.messages,
      { ...assistantMessage, workflowId: validationActivity.workflowId }
    ],
    workflow: {
      ...validationActivity,
      approvedPlan: currentState.workflow.approvedPlan,
      structuredResult: currentState.workflow.structuredResult,
      validationFindings: validationResult.pass
        ? null
        : validationResult.findings?.length
          ? validationResult.findings.join("\n")
          : validationMessageContent,
      repairCount: currentState.workflow.repairCount
    },
    contextTokens:
      typeof validationResultRaw.totalTokens === "number"
        ? validationResultRaw.totalTokens
        : nextStateBase.contextTokens,
    contextTokensExact: typeof validationResultRaw.totalTokens === "number",
    conversationTokens:
      typeof validationResultRaw.totalTokens === "number"
        ? nextStateBase.conversationTokens + validationResultRaw.totalTokens
        : nextStateBase.conversationTokens,
    conversationTokensExact:
      nextStateBase.conversationTokensExact && typeof validationResultRaw.totalTokens === "number",
    contextWindowTokens: contextWindowTokens ?? DEFAULT_CONTEXT_WINDOW_TOKENS
  };

  if (validationResult.pass) {
    const doneWorkflow = transitionWorkflow(stateAfterValidationBase.workflow, "done", {
      expectedAction: defaultExpectedAction("done"),
      validationFindings: null
    });
    const finalState: UserChatState = {
      ...stateAfterValidationBase,
      workflow: appendWorkflowActivity(doneWorkflow, "done", validationMessageContent)
    };

    await updateStateForWorkflow(userId, finalState);
    sendSseActivity(responseTarget, finalState.workflow.activityLog[finalState.workflow.activityLog.length - 1]);
    sendSseMessage(responseTarget, assistantMessage);
    sendSseWorkflow(responseTarget, finalState.workflow);
    sendSseState(responseTarget, finalState);
    return finalState;
  }

  const shouldRepair = stateAfterValidationBase.workflow.repairCount < MAX_REPAIR_CYCLES;
  const findings = validationResult.findings ?? [];
  const validationHoldAction = getValidationHoldAction(findings);

  if (!shouldRepair) {
    const doneWorkflow = transitionWorkflow(stateAfterValidationBase.workflow, "done", {
      expectedAction: defaultExpectedAction("done"),
      validationFindings: findings.length ? findings.join("\n") : validationHoldAction
    });
    const limitSummary = buildMessageContentFromValidation(
      validationResult,
      "limit",
      `${executionSummaryFallback}\n\nАвтомат завершен с замечаниями после лимита исправлений.`
    );
    const finalAssistantMessage =
      stateAfterValidationBase.messages[stateAfterValidationBase.messages.length - 1]?.role === "assistant"
        ? {
            ...stateAfterValidationBase.messages[stateAfterValidationBase.messages.length - 1],
            content: limitSummary
          }
        : {
            ...assistantMessage,
            content: limitSummary
          };
    const heldState: UserChatState = {
      ...stateAfterValidationBase,
      workflow: appendWorkflowActivity(doneWorkflow, "done", limitSummary),
      messages:
        stateAfterValidationBase.messages.length > 0 &&
        stateAfterValidationBase.messages[stateAfterValidationBase.messages.length - 1]?.role === "assistant"
          ? [
              ...stateAfterValidationBase.messages.slice(0, -1),
              {
                ...finalAssistantMessage,
                workflowId: doneWorkflow.workflowId
              }
            ]
          : [...stateAfterValidationBase.messages, { ...finalAssistantMessage, workflowId: doneWorkflow.workflowId }]
    };

    await updateStateForWorkflow(userId, heldState);
    sendSseActivity(responseTarget, heldState.workflow.activityLog[heldState.workflow.activityLog.length - 1]);
    sendSseMessage(responseTarget, heldState.messages[heldState.messages.length - 1]);
    sendSseWorkflow(responseTarget, heldState.workflow);
    sendSseState(responseTarget, heldState);
    return heldState;
  }

  const repairWorkflow = transitionWorkflow(stateAfterValidationBase.workflow, "execution", {
    repairCount: stateAfterValidationBase.workflow.repairCount + 1,
    validationFindings: findings.length ? findings.join("\n") : validationHoldAction,
    expectedAction: "Исполнитель дорабатывает результат по замечаниям валидатора."
  });
  const repairedState: UserChatState = {
    ...stateAfterValidationBase,
    workflow: repairWorkflow
  };

  await updateStateForWorkflow(userId, repairedState);
  sendSseActivity(responseTarget, repairWorkflow.activityLog[repairWorkflow.activityLog.length - 1]);
  sendSseMessage(responseTarget, assistantMessage);
  sendSseWorkflow(responseTarget, repairWorkflow);
  sendSseState(responseTarget, repairedState);

  const repairUserMessage: StoredMessage = {
    id: createId(),
    role: "user",
    content: findings.length ? `Замечания валидатора: ${findings.join("; ")}` : validationHoldAction,
    workflowId: repairWorkflow.workflowId
  };
  const repairedExecutionState = await handleExecutionStage(
    responseTarget,
    userId,
    repairedState,
    repairUserMessage,
    true
  );

  if (repairedExecutionState.workflow.stage !== "validation") {
    return repairedExecutionState;
  }

  return handleValidationStage(responseTarget, userId, repairedExecutionState);
}

async function runWorkflowTurn(
  responseTarget: express.Response,
  userId: string,
  state: UserChatState,
  content: string,
  attachments: Attachment[]
) {
  const currentWorkflow = state.workflow;
  const userMessage = buildUserMessage(content, { attachments });
  const currentStage = currentWorkflow.stage;
  const shouldStartNewWorkflow = currentStage === "done" || currentWorkflow.activityLog.length === 0;
  const activeState = shouldStartNewWorkflow
    ? {
        ...state,
        workflow: startNewWorkflow(currentWorkflow)
      }
    : state;
  const normalizedUserMessage: StoredMessage = {
    ...userMessage,
    workflowId: activeState.workflow.workflowId
  };

  if (activeState.workflow.stage === "execution" || activeState.workflow.stage === "validation") {
    throw new Error("Workflow is locked in execution/validation. Wait for it to finish before sending a new prompt.");
  }

  if (activeState.workflow.stage === "done") {
    throw new Error("Workflow is unexpectedly done before planning started.");
  }

  const latestPlanningAssistantMessage = latestAssistantMessage(activeState.messages, activeState.workflow.workflowId);
  const hasAssistantResponseInCurrentWorkflow = Boolean(latestPlanningAssistantMessage);
  const hasApprovedPlanCandidate = hasAssistantPlan(latestPlanningAssistantMessage);

  if (isApprovalMessage(content) && activeState.workflow.stage === "planning") {
    if (!hasApprovedPlanCandidate) {
      return answerPlanningTransitionRefusal(
        responseTarget,
        userId,
        activeState,
        normalizedUserMessage,
        APPROVAL_BEFORE_PLAN_REPLY,
        "Попытка утверждения до готового плана отклонена.",
        "Сначала получите план, затем утвердите его."
      );
    }

    const approvedPlan = latestPlanningAssistantMessage?.content ?? "";
    const planningApprovalState: UserChatState = {
      ...activeState,
      workflow: transitionWorkflow(activeState.workflow, "execution", {
        approvedPlan,
        expectedAction: "Исполнитель структурирует утвержденный план."
      })
    };

    await updateStateForWorkflow(userId, planningApprovalState);
    const executionState = await handleExecutionStage(
      responseTarget,
      userId,
      {
        ...planningApprovalState,
        workflow: appendWorkflowActivity(planningApprovalState.workflow, "execution", "План утвержден пользователем.")
      },
      normalizedUserMessage,
      false
    );

    if (executionState.workflow.stage !== "validation") {
      return executionState;
    }

    return handleValidationStage(responseTarget, userId, executionState);
  }

  if (activeState.workflow.stage === "planning") {
    if (hasAssistantResponseInCurrentWorkflow && isForbiddenPlanningTransitionRequest(content)) {
      return answerPlanningTransitionRefusal(
        responseTarget,
        userId,
        activeState,
        normalizedUserMessage,
        FORBIDDEN_PLANNING_SKIP_REPLY,
        "Попытка пропустить этап workflow отклонена.",
        defaultExpectedAction("planning")
      );
    }

    return handlePlanningStage(responseTarget, userId, activeState, normalizedUserMessage);
  }

  throw new Error(`Unsupported workflow stage: ${activeState.workflow.stage}`);
}

function sendInvalidUserId(response: express.Response) {
  response.status(400).json({
    error: "userId must be an 8-128 character string using letters, numbers, _ or -."
  });
}

function getWorkflowErrorStatus(message: string) {
  return message.startsWith("Workflow is locked") ? 409 : 502;
}

function setSseHeaders(response: express.Response) {
  response.status(200);
  response.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  response.setHeader("Cache-Control", "no-cache, no-transform");
  response.setHeader("Connection", "keep-alive");
  response.flushHeaders();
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

  response.json(getUserState(userId));
});

app.get("/api/invariants", (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  response.json({
    invariants: getUserState(userId).invariants
  });
});

app.put("/api/invariants", async (request, response) => {
  const userId = parseUserId(request.body?.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);

  if (currentState.workflow.stage !== "done") {
    response.status(409).json({
      error: "Invariants can be edited only when workflow is done."
    });
    return;
  }

  const nextState: UserChatState = {
    ...currentState,
    invariants: normalizeInvariantList(request.body?.invariants)
  };

  setUserState(userId, nextState);
  await enqueuePersist();

  response.json({
    invariants: store.users[userId].invariants
  });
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
  setUserState(userId, {
    ...migratedState,
    invariants: currentState.invariants.length > 0 ? currentState.invariants : migratedState.invariants
  });
  await enqueuePersist();

  response.json(store.users[userId]);
});

app.delete("/api/history", async (request, response) => {
  const userId = parseUserId(request.query.userId);

  if (!userId) {
    sendInvalidUserId(response);
    return;
  }

  const currentState = getUserState(userId);

  delete store.users[userId];
  setUserState(userId, {
    ...createEmptyState(),
    invariants: currentState.invariants
  });
  await enqueuePersist();

  response.json(store.users[userId]);
});

app.post("/api/chat", async (request, response) => {
  try {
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

    const currentState = getUserState(userId);
    if (currentState.workflow.stage === "execution" || currentState.workflow.stage === "validation") {
      response.status(409).json({
        error: "Workflow is locked in execution/validation. Wait for it to finish before sending a new prompt."
      });
      return;
    }

    const fakeResponse = {
      write() {
        return true;
      },
      end() {
        return undefined;
      }
    } as unknown as express.Response;

    const finalState = await runWorkflowTurn(
      fakeResponse,
      userId,
      currentState,
      content,
      attachmentValidation.attachments
    );

    response.json(finalState);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";

    response.status(getWorkflowErrorStatus(message)).json({
      error: message
    });
  }
});

app.post("/api/chat/stream", async (request, response) => {
  setSseHeaders(response);

  const userId = parseUserId(request.body?.userId);
  const content = typeof request.body?.content === "string" ? request.body.content.trim() : "";
  const attachmentValidation = validateIncomingAttachments(request.body?.attachments);

  if (!userId) {
    sendSseError(response, "userId must be an 8-128 character string using letters, numbers, _ or -.");
    return;
  }

  if (attachmentValidation.error) {
    sendSseError(response, attachmentValidation.error);
    return;
  }

  if (!content && attachmentValidation.attachments.length === 0) {
    sendSseError(response, "Request body must include text content or one attachment.");
    return;
  }

  const currentState = getUserState(userId);

  if (currentState.workflow.stage === "execution" || currentState.workflow.stage === "validation") {
    sendSseError(
      response,
      "Workflow is locked in execution/validation. Wait for it to finish before sending a new prompt."
    );
    return;
  }

  try {
    const finalState = await runWorkflowTurn(
      response,
      userId,
      currentState,
      content,
      attachmentValidation.attachments
    );

    if (!response.writableEnded) {
      sendSseDone(response, finalState);
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown DeepSeek API error.";
    sendSseError(response, message);
  }
});

app.listen(port, () => {
  console.log(`DeepSeek chat API listening on http://localhost:${port}`);
});
