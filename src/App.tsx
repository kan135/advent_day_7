import { Paperclip, Plus, Save, Send, ShieldCheck, Trash2, X } from "lucide-react";
import { ChangeEvent, FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";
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

type UiAttachment = {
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
  workflowId?: string | null;
};

type HealthResponse = {
  model: string;
  configured: boolean;
  contextWindowTokens: number | null;
};

type StoredChatState = {
  messages: UiMessage[];
  invariants: AssistantInvariant[];
  workflow: WorkflowState;
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt?: string;
};

type InvariantResponse = {
  invariants: AssistantInvariant[];
};

const LEGACY_STORAGE_KEY = "deepseek-telegram-chat:messages";
const USER_ID_STORAGE_KEY = "deepseek-telegram-chat:user-id";
const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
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
  technical_decision: "Техрешение",
  stack_constraint: "Стек",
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

function createDefaultWorkflow(): WorkflowState {
  const now = new Date().toISOString();

  return {
    stage: "done",
    currentStep: "idle",
    expectedAction: "Отправьте новый запрос, чтобы начать следующий workflow.",
    workflowId: createId(),
    approvedPlan: null,
    structuredResult: null,
    validationFindings: null,
    repairCount: 0,
    activityLog: [],
    updatedAt: now
  };
}

function normalizeWorkflow(value: unknown): WorkflowState {
  if (!value || typeof value !== "object") {
    return createDefaultWorkflow();
  }

  const candidate = value as Partial<WorkflowState>;
  const stage =
    candidate.stage === "planning" ||
    candidate.stage === "execution" ||
    candidate.stage === "validation" ||
    candidate.stage === "done"
      ? candidate.stage
      : "done";

  return {
    stage,
    currentStep:
      candidate.currentStep === "planning" ||
      candidate.currentStep === "execution" ||
      candidate.currentStep === "validation"
        ? candidate.currentStep
        : "idle",
    expectedAction:
      typeof candidate.expectedAction === "string" && candidate.expectedAction.trim()
        ? candidate.expectedAction
        : stage === "planning"
          ? "Утвердите план текстом или отправьте правки/ответы."
          : stage === "execution"
            ? "Исполнитель структурирует утвержденный план."
            : stage === "validation"
              ? "Валидатор проверяет факты и смысл."
              : "Отправьте новый запрос, чтобы начать следующий workflow.",
    workflowId: typeof candidate.workflowId === "string" && candidate.workflowId.trim() ? candidate.workflowId : createId(),
    approvedPlan: typeof candidate.approvedPlan === "string" && candidate.approvedPlan.trim() ? candidate.approvedPlan : null,
    structuredResult:
      typeof candidate.structuredResult === "string" && candidate.structuredResult.trim()
        ? candidate.structuredResult
        : null,
    validationFindings:
      typeof candidate.validationFindings === "string" && candidate.validationFindings.trim()
        ? candidate.validationFindings
        : null,
    repairCount:
      typeof candidate.repairCount === "number" && Number.isInteger(candidate.repairCount) && candidate.repairCount >= 0
        ? candidate.repairCount
        : 0,
    activityLog: Array.isArray(candidate.activityLog)
      ? candidate.activityLog.flatMap((entry) => {
          if (!entry || typeof entry !== "object") {
            return [];
          }

          const activity = entry as Partial<WorkflowActivity>;

          if (
            typeof activity.id !== "string" ||
            typeof activity.at !== "string" ||
            !activity.text ||
            typeof activity.text !== "string"
          ) {
            return [];
          }

          return [
            {
              id: activity.id,
              at: activity.at,
              stage:
                activity.stage === "planning" ||
                activity.stage === "execution" ||
                activity.stage === "validation" ||
                activity.stage === "done"
                  ? activity.stage
                  : "done",
              text: activity.text
            }
          ];
        })
      : [],
    updatedAt: typeof candidate.updatedAt === "string" && candidate.updatedAt.trim() ? candidate.updatedAt : new Date().toISOString()
  };
}

function isInvariantCategory(value: unknown): value is InvariantCategory {
  return typeof value === "string" && INVARIANT_CATEGORIES.includes(value as InvariantCategory);
}

function normalizeInvariant(value: unknown): AssistantInvariant | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const candidate = value as Partial<AssistantInvariant>;
  const text = typeof candidate.text === "string" ? candidate.text.trim() : "";

  if (!text) {
    return null;
  }

  const now = new Date().toISOString();

  return {
    id: typeof candidate.id === "string" && candidate.id.trim() ? candidate.id : createId(),
    category: isInvariantCategory(candidate.category) ? candidate.category : "other",
    text: text.slice(0, MAX_INVARIANT_TEXT_LENGTH),
    createdAt: typeof candidate.createdAt === "string" && candidate.createdAt.trim() ? candidate.createdAt : now,
    updatedAt: typeof candidate.updatedAt === "string" && candidate.updatedAt.trim() ? candidate.updatedAt : now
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

function getLatestAssistantMeta(messages: UiMessage[]) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];

    if (message.role === "assistant" && message.meta) {
      return message.meta;
    }
  }

  return null;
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
      const invariants = normalizeInvariantList(stored.invariants);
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
        invariants,
        workflow: createDefaultWorkflow(),
        contextTokens: Math.max(0, contextTokens),
        contextTokensExact:
          typeof stored.contextTokensExact === "boolean"
            ? stored.contextTokensExact
            : derivedContextTokens.contextTokensExact,
        conversationTokens: conversationTokensInfo.conversationTokens,
        conversationTokensExact: conversationTokensInfo.conversationTokensExact,
        contextWindowTokens,
        updatedAt: typeof stored.updatedAt === "string" ? stored.updatedAt : new Date().toISOString()
      };
    }

    const messages = parsed.filter(isUiMessage);
    const derivedContextTokens = deriveContextTokensInfo(messages);
    const conversationTokensInfo = deriveConversationTokens(messages);

    return {
      messages,
      invariants: [],
      workflow: createDefaultWorkflow(),
      contextTokens: derivedContextTokens.contextTokens,
      contextTokensExact: derivedContextTokens.contextTokensExact,
      conversationTokens: conversationTokensInfo.conversationTokens,
      conversationTokensExact: conversationTokensInfo.conversationTokensExact,
      contextWindowTokens: DEFAULT_CONTEXT_WINDOW_TOKENS,
      updatedAt: new Date().toISOString()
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

function getWorkflowStageLabel(stage: WorkflowStage) {
  switch (stage) {
    case "planning":
      return "Планирование";
    case "execution":
      return "Исполнение";
    case "validation":
      return "Валидация";
    case "done":
      return "Готово";
  }
}

function getWorkflowStepLabel(step: WorkflowStep) {
  switch (step) {
    case "idle":
      return "ожидание";
    case "planning":
      return "планирование";
    case "execution":
      return "исполнение";
    case "validation":
      return "проверка";
  }
}

function parseSseBlock(block: string) {
  let event = "message";
  const dataLines: string[] = [];

  for (const rawLine of block.split(/\r?\n/)) {
    if (rawLine.startsWith("event:")) {
      event = rawLine.slice(6).trim();
      continue;
    }

    if (rawLine.startsWith("data:")) {
      dataLines.push(rawLine.slice(5).trimStart());
    }
  }

  const dataText = dataLines.join("\n");

  return {
    event,
    data: dataText.trim().length > 0 ? JSON.parse(dataText) : null
  };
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

export default function App() {
  const [userId] = useState(getOrCreateUserId);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [invariants, setInvariants] = useState<AssistantInvariant[]>([]);
  const [contextTokens, setContextTokens] = useState(0);
  const [contextTokensExact, setContextTokensExact] = useState(true);
  const [conversationTokens, setConversationTokens] = useState(0);
  const [conversationTokensExact, setConversationTokensExact] = useState(true);
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [workflow, setWorkflow] = useState<WorkflowState>(createDefaultWorkflow);
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [isSavingInvariants, setIsSavingInvariants] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveActivities, setLiveActivities] = useState<WorkflowActivity[]>([]);
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const attachmentInputRef = useRef<HTMLInputElement | null>(null);
  const attachmentSelectionIdRef = useRef(0);

  const hasMessages = messages.length > 0;
  const isBusy = isSending || isLoadingHistory;
  const canCompose = !isBusy && (workflow.stage === "planning" || workflow.stage === "done");
  const canEditInvariants = !isBusy && !isSavingInvariants && workflow.stage === "done";

  function applyChatState(state: StoredChatState) {
    setMessages(state.messages);
    setInvariants(normalizeInvariantList(state.invariants));
    setWorkflow(state.workflow ?? createDefaultWorkflow());
    setContextTokens(state.contextTokens);
    setContextTokensExact(state.contextTokensExact);
    setConversationTokens(state.conversationTokens);
    setConversationTokensExact(state.conversationTokensExact);
    setContextWindowTokens(state.contextWindowTokens);
    const latestMeta = getLatestAssistantMeta(state.messages);
    if (latestMeta) {
      setModel(latestMeta.model);
    }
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
      } catch {
        // Keep the local fallback when the dev API is temporarily unavailable.
      }
    }

    void loadHealth();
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
          setLiveActivities([]);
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
  }, [messages, isSending, isLoadingHistory, liveActivities, workflow.stage]);

  async function handleAttachmentChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0] ?? null;
    const requestId = attachmentSelectionIdRef.current + 1;
    attachmentSelectionIdRef.current = requestId;

    input.value = "";

    if (!file || !canCompose) {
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
    if (!canCompose) {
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

    if ((!content && !attachment) || !canCompose) {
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
    setLiveActivities([]);
    setIsSending(true);

    let receivedState = false;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream"
        },
        body: JSON.stringify({
          userId,
          content,
          attachments: attachment ? [attachment] : []
        })
      });

      if (!response.body) {
        throw new Error("Не удалось получить поток ответа DeepSeek.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });

        let separatorIndex = buffer.indexOf("\n\n");
        while (separatorIndex >= 0) {
          const rawEvent = buffer.slice(0, separatorIndex);
          buffer = buffer.slice(separatorIndex + 2);
          separatorIndex = buffer.indexOf("\n\n");

          if (!rawEvent.trim()) {
            continue;
          }

          let parsedEvent: { event: string; data: unknown };
          try {
            parsedEvent = parseSseBlock(rawEvent);
          } catch {
            continue;
          }

          switch (parsedEvent.event) {
            case "workflow": {
              const candidate = parsedEvent.data as { workflow?: WorkflowState };
              if (candidate.workflow) {
                setWorkflow(normalizeWorkflow(candidate.workflow));
              }
              break;
            }
            case "activity": {
              const candidate = parsedEvent.data as { activity?: WorkflowActivity };
              if (candidate.activity) {
                setLiveActivities((current) => [...current, candidate.activity!].slice(-4));
              }
              break;
            }
            case "message": {
              const candidate = parsedEvent.data as { message?: UiMessage };
              if (candidate.message) {
                setMessages((current) => {
                  if (current.some((message) => message.id === candidate.message!.id)) {
                    return current.map((message) =>
                      message.id === candidate.message!.id ? candidate.message! : message
                    );
                  }

                  return [...current, candidate.message!];
                });
              }
              break;
            }
            case "state": {
              const candidate = parsedEvent.data as { state?: StoredChatState };
              if (candidate.state) {
                receivedState = true;
                applyChatState(candidate.state);
              }
              break;
            }
            case "error": {
              const candidate = parsedEvent.data as { error?: string };
              throw new Error(candidate.error || "Не удалось получить ответ DeepSeek.");
            }
            case "done": {
              const candidate = parsedEvent.data as { state?: StoredChatState };
              if (candidate.state) {
                receivedState = true;
                applyChatState(candidate.state);
              }
              break;
            }
            default:
              break;
          }
        }

        if (done) {
          break;
        }
      }

      if (!response.ok) {
        throw new Error("Не удалось получить ответ DeepSeek.");
      }

    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось получить ответ DeepSeek.";

      setError(message);
      if (!receivedState) {
        setMessages((current) => current.filter((messageItem) => messageItem.id !== userMessage.id));
        setDraft(content);
        setSelectedAttachment(attachment);
      }
      inputRef.current?.focus();
    } finally {
      setIsSending(false);
      setLiveActivities([]);
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  }

  function addInvariant() {
    if (!canEditInvariants || invariants.length >= MAX_INVARIANTS) {
      return;
    }

    const now = new Date().toISOString();

    setInvariants((current) => [
      ...current,
      {
        id: createId(),
        category: "other",
        text: "",
        createdAt: now,
        updatedAt: now
      }
    ]);
  }

  function updateInvariant(
    id: string,
    patch: Partial<Pick<AssistantInvariant, "category" | "text">>
  ) {
    if (!canEditInvariants) {
      return;
    }

    setInvariants((current) =>
      current.map((invariant) =>
        invariant.id === id
          ? {
              ...invariant,
              ...patch,
              text:
                typeof patch.text === "string"
                  ? patch.text.slice(0, MAX_INVARIANT_TEXT_LENGTH)
                  : invariant.text,
              updatedAt: new Date().toISOString()
            }
          : invariant
      )
    );
  }

  function removeInvariant(id: string) {
    if (!canEditInvariants) {
      return;
    }

    setInvariants((current) => current.filter((invariant) => invariant.id !== id));
  }

  async function saveInvariants() {
    if (!canEditInvariants) {
      return;
    }

    setIsSavingInvariants(true);
    setError(null);

    try {
      const response = await requestJson<InvariantResponse>(
        "/api/invariants",
        {
          method: "PUT",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            invariants
          })
        },
        "Не удалось сохранить инварианты."
      );

      setInvariants(normalizeInvariantList(response.invariants));
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось сохранить инварианты.";

      setError(message);
    } finally {
      setIsSavingInvariants(false);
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
      invariants,
      workflow,
      contextTokens,
      contextTokensExact,
      conversationTokens,
      conversationTokensExact,
      contextWindowTokens,
      updatedAt: new Date().toISOString()
    };

    setMessages([]);
    setWorkflow(createDefaultWorkflow());
    setLiveActivities([]);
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

  return (
    <main className="app-shell">
      <section className="chat-panel" aria-label="DeepSeek chat">
        <header className="chat-header">
          <div className="chat-avatar" aria-hidden="true">
            D
          </div>
          <div className="chat-title">
            <h1>DeepSeek</h1>
            <span>{isLoadingHistory ? "загрузка истории..." : isSending ? "обновление workflow..." : "API chat"}</span>
            <div className={`workflow-stage-chip workflow-stage-chip--${workflow.stage}`}>
              {getWorkflowStageLabel(workflow.stage)}
            </div>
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
              <div className="message-bubble workflow-live-panel" aria-label="Live activity">
                <div className="workflow-live-title">Активность</div>
                <div className="workflow-live-status">
                  {getWorkflowStageLabel(workflow.stage)} · {getWorkflowStepLabel(workflow.currentStep)}
                </div>
                <div className="workflow-live-list">
                  {(liveActivities.length > 0 ? liveActivities : workflow.activityLog.slice(-3)).map((activity) => (
                    <div key={activity.id} className="workflow-live-item">
                      {activity.text}
                    </div>
                  ))}
                </div>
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

        <div className="workflow-panel" aria-label="Workflow status">
          <div className="workflow-panel-row">
            <span className="workflow-panel-label">Стадия</span>
            <span className={`workflow-stage-chip workflow-stage-chip--${workflow.stage}`}>
              {getWorkflowStageLabel(workflow.stage)}
            </span>
          </div>
          <div className="workflow-panel-row">
            <span className="workflow-panel-label">Шаг</span>
            <span>{getWorkflowStepLabel(workflow.currentStep)}</span>
          </div>
          <div className="workflow-panel-action">{workflow.expectedAction}</div>
          {(isSending ? liveActivities : workflow.activityLog.slice(-3)).length > 0 && (
            <div className="workflow-panel-activity">
              {(isSending ? liveActivities : workflow.activityLog.slice(-3)).map((activity) => (
                <div key={activity.id}>{activity.text}</div>
              ))}
            </div>
          )}
        </div>

        <div className="invariants-panel" aria-label="Инварианты ассистента">
          <div className="invariants-panel-header">
            <div className="invariants-heading">
              <div className="invariants-title">
                <ShieldCheck size={16} strokeWidth={2.2} />
                <span>Инварианты</span>
              </div>
              <div className="invariants-subtitle">
                {invariants.length > 0
                  ? `${invariants.length}/${MAX_INVARIANTS} правил`
                  : "Правила не заданы"}
              </div>
            </div>
            <div className="invariants-actions">
              <button
                className="mini-icon-button"
                type="button"
                onClick={addInvariant}
                disabled={!canEditInvariants || invariants.length >= MAX_INVARIANTS}
                aria-label="Добавить инвариант"
                title="Добавить инвариант"
              >
                <Plus size={16} strokeWidth={2.4} />
              </button>
              <button
                className="mini-icon-button"
                type="button"
                onClick={() => void saveInvariants()}
                disabled={!canEditInvariants}
                aria-label="Сохранить инварианты"
                title="Сохранить инварианты"
              >
                <Save size={16} strokeWidth={2.3} />
              </button>
            </div>
          </div>

          {invariants.length === 0 ? (
            <div className="invariants-empty">
              Нет активных инвариантов.
            </div>
          ) : (
            <div className="invariants-list">
              {invariants.map((invariant) => (
                <div className="invariant-item" key={invariant.id}>
                  <div className="invariant-controls">
                    <select
                      value={invariant.category}
                      onChange={(event) =>
                        updateInvariant(invariant.id, {
                          category: event.target.value as InvariantCategory
                        })
                      }
                      disabled={!canEditInvariants}
                      aria-label="Категория инварианта"
                    >
                      {INVARIANT_CATEGORIES.map((category) => (
                        <option key={category} value={category}>
                          {INVARIANT_CATEGORY_LABELS[category]}
                        </option>
                      ))}
                    </select>
                    <button
                      className="mini-icon-button"
                      type="button"
                      onClick={() => removeInvariant(invariant.id)}
                      disabled={!canEditInvariants}
                      aria-label="Удалить инвариант"
                      title="Удалить инвариант"
                    >
                      <Trash2 size={15} strokeWidth={2.2} />
                    </button>
                  </div>
                  <textarea
                    value={invariant.text}
                    onChange={(event) =>
                      updateInvariant(invariant.id, {
                        text: event.target.value
                      })
                    }
                    maxLength={MAX_INVARIANT_TEXT_LENGTH}
                    rows={2}
                    disabled={!canEditInvariants}
                    placeholder="Текст инварианта"
                    aria-label="Текст инварианта"
                  />
                </div>
              ))}
            </div>
          )}
        </div>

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
              disabled={!canCompose}
              aria-label="Сообщение"
            />
            <button
              className="icon-button attachment-button"
              type="button"
              onClick={openAttachmentPicker}
              disabled={!canCompose}
              aria-label="Прикрепить файл"
              title="Прикрепить файл"
              >
              <Paperclip size={19} strokeWidth={2.1} />
            </button>
            <button
              className="send-button"
              type="submit"
              disabled={(!draft.trim() && !selectedAttachment) || !canCompose}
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
            disabled={!canCompose}
            tabIndex={-1}
            aria-hidden="true"
          />
        </form>
      </section>
    </main>
  );
}
