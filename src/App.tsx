import { Briefcase, BookOpenText, Clock3, Paperclip, RefreshCw, Send, Trash2, X } from "lucide-react";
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

type ShortTermPreview = {
  id: string;
  role: Role;
  content: string;
  attachmentNames: string[];
};

type ShortTermMemorySnapshot = {
  messageCount: number;
  userMessageCount: number;
  assistantMessageCount: number;
  latestPreviews: ShortTermPreview[];
  updatedAt: string;
};

type MemorySnapshot = {
  shortTerm: ShortTermMemorySnapshot;
  workingMemory: WorkingMemoryState;
  longTermMemory: LongTermMemoryState;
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
};

type StoredChatState = {
  messages: UiMessage[];
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  memoryTokens: number;
  memoryTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt?: string;
  memory?: MemorySnapshot;
  memoryUpdateError?: string | null;
};

type MemoryTab = "shortTerm" | "workingMemory" | "longTermMemory";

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
    updatedAt: ""
  };
}

function createEmptyLongTermMemoryState(): LongTermMemoryState {
  return {
    profileFacts: [],
    preferences: [],
    decisions: [],
    knowledge: [],
    updatedAt: ""
  };
}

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

function normalizeStringList(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  const result: string[] = [];

  for (const entry of value) {
    if (typeof entry !== "string") {
      continue;
    }

    const normalized = entry.trim();

    if (!normalized || result.includes(normalized)) {
      continue;
    }

    result.push(normalized);
  }

  return result;
}

function normalizeWorkingMemoryState(value: unknown) {
  if (!value || typeof value !== "object") {
    return createEmptyWorkingMemoryState();
  }

  const candidate = value as Partial<WorkingMemoryState>;

  return {
    title: typeof candidate.title === "string" ? candidate.title.trim() : "",
    goal: typeof candidate.goal === "string" ? candidate.goal.trim() : "",
    status: typeof candidate.status === "string" ? candidate.status.trim() : "",
    constraints: normalizeStringList(candidate.constraints),
    decisions: normalizeStringList(candidate.decisions),
    taskFacts: normalizeStringList(candidate.taskFacts),
    relevantFiles: normalizeStringList(candidate.relevantFiles),
    openQuestions: normalizeStringList(candidate.openQuestions),
    nextSteps: normalizeStringList(candidate.nextSteps),
    updatedAt: typeof candidate.updatedAt === "string" ? candidate.updatedAt : ""
  };
}

function normalizeLongTermMemoryState(value: unknown) {
  if (!value || typeof value !== "object") {
    return createEmptyLongTermMemoryState();
  }

  const candidate = value as Partial<LongTermMemoryState>;

  return {
    profileFacts: normalizeStringList(candidate.profileFacts),
    preferences: normalizeStringList(candidate.preferences),
    decisions: normalizeStringList(candidate.decisions),
    knowledge: normalizeStringList(candidate.knowledge),
    updatedAt: typeof candidate.updatedAt === "string" ? candidate.updatedAt : ""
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

function summarizeShortTerm(messages: UiMessage[]): ShortTermMemorySnapshot {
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
    updatedAt: new Date().toISOString()
  };
}

function normalizeMemorySnapshot(value: unknown): MemorySnapshot {
  if (!value || typeof value !== "object") {
    return {
      shortTerm: summarizeShortTerm([]),
      workingMemory: createEmptyWorkingMemoryState(),
      longTermMemory: createEmptyLongTermMemoryState()
    };
  }

  const candidate = value as Partial<MemorySnapshot>;

  return {
    shortTerm:
      candidate.shortTerm && typeof candidate.shortTerm === "object"
        ? {
            messageCount:
              typeof candidate.shortTerm.messageCount === "number" ? candidate.shortTerm.messageCount : 0,
            userMessageCount:
              typeof candidate.shortTerm.userMessageCount === "number"
                ? candidate.shortTerm.userMessageCount
                : 0,
            assistantMessageCount:
              typeof candidate.shortTerm.assistantMessageCount === "number"
                ? candidate.shortTerm.assistantMessageCount
                : 0,
            latestPreviews: Array.isArray(candidate.shortTerm.latestPreviews)
              ? candidate.shortTerm.latestPreviews.flatMap((preview) => {
                  if (!preview || typeof preview !== "object") {
                    return [];
                  }

                  const current = preview as Partial<ShortTermPreview>;
                  const id = typeof current.id === "string" ? current.id : "";
                  const role = current.role === "assistant" || current.role === "user" ? current.role : null;
                  const content = typeof current.content === "string" ? current.content : "";

                  if (!id || !role) {
                    return [];
                  }

                  return [
                    {
                      id,
                      role,
                      content,
                      attachmentNames: normalizeStringList(current.attachmentNames)
                    }
                  ];
                })
              : [],
            updatedAt: typeof candidate.shortTerm.updatedAt === "string" ? candidate.shortTerm.updatedAt : ""
          }
        : summarizeShortTerm([]),
    workingMemory: normalizeWorkingMemoryState(candidate.workingMemory),
    longTermMemory: normalizeLongTermMemoryState(candidate.longTermMemory)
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
        memoryTokens: 0,
        memoryTokensExact: true,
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
      memoryTokens: 0,
      memoryTokensExact: true,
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

export default function App() {
  const [userId] = useState(getOrCreateUserId);
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [contextTokens, setContextTokens] = useState(0);
  const [contextTokensExact, setContextTokensExact] = useState(true);
  const [conversationTokens, setConversationTokens] = useState(0);
  const [conversationTokensExact, setConversationTokensExact] = useState(true);
  const [memoryTokens, setMemoryTokens] = useState(0);
  const [memoryTokensExact, setMemoryTokensExact] = useState(true);
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [shortTermMemory, setShortTermMemory] = useState<ShortTermMemorySnapshot>(() =>
    summarizeShortTerm([])
  );
  const [workingMemory, setWorkingMemory] = useState<WorkingMemoryState>(createEmptyWorkingMemoryState);
  const [longTermMemory, setLongTermMemory] = useState<LongTermMemoryState>(createEmptyLongTermMemoryState);
  const [memoryUpdateError, setMemoryUpdateError] = useState<string | null>(null);
  const [selectedMemoryTab, setSelectedMemoryTab] = useState<MemoryTab>("shortTerm");
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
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
    setMemoryTokens(state.memoryTokens);
    setMemoryTokensExact(state.memoryTokensExact);
    setContextWindowTokens(state.contextWindowTokens);

    if (state.memory) {
      setShortTermMemory(state.memory.shortTerm);
      setWorkingMemory(normalizeWorkingMemoryState(state.memory.workingMemory));
      setLongTermMemory(normalizeLongTermMemoryState(state.memory.longTermMemory));
    } else {
      setShortTermMemory(summarizeShortTerm(state.messages));
    }

    if ("memoryUpdateError" in state) {
      setMemoryUpdateError(state.memoryUpdateError ?? null);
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
      memoryTokens,
      memoryTokensExact,
      contextWindowTokens
    };

    setMessages([]);
    setContextTokens(0);
    setContextTokensExact(true);
    setConversationTokens(0);
    setConversationTokensExact(true);
    setMemoryTokens(0);
    setMemoryTokensExact(true);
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

  async function clearWorkingMemory() {
    if (isBusy || !hasWorkingMemoryContent(workingMemory)) {
      return;
    }

    const confirmed = window.confirm("Сбросить рабочую память текущей задачи?");
    if (!confirmed) {
      return;
    }

    try {
      const snapshot = await requestJson<StoredChatState>(
        `/api/memory/working?userId=${encodeURIComponent(userId)}`,
        {
          method: "DELETE"
        },
        "Не удалось сбросить рабочую память."
      );

      applyChatState(snapshot);
      setError(null);
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось сбросить рабочую память.";

      setError(message);
    }
  }

  async function clearLongTermMemory() {
    if (isBusy || !hasLongTermMemoryContent(longTermMemory)) {
      return;
    }

    const confirmed = window.confirm("Сбросить долговременную память профиля?");
    if (!confirmed) {
      return;
    }

    try {
      const snapshot = await requestJson<StoredChatState>(
        `/api/memory/long-term?userId=${encodeURIComponent(userId)}`,
        {
          method: "DELETE"
        },
        "Не удалось сбросить долговременную память."
      );

      applyChatState(snapshot);
      setError(null);
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось сбросить долговременную память.";

      setError(message);
    }
  }

  function resetSelectedMemory() {
    if (selectedMemoryTab === "shortTerm") {
      void clearMessages();
      return;
    }

    if (selectedMemoryTab === "workingMemory") {
      void clearWorkingMemory();
      return;
    }

    void clearLongTermMemory();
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

  const memoryTabButtons = [
    {
      id: "shortTerm" as const,
      label: "Краткосрочная",
      icon: Clock3
    },
    {
      id: "workingMemory" as const,
      label: "Рабочая",
      icon: Briefcase
    },
    {
      id: "longTermMemory" as const,
      label: "Долговременная",
      icon: BookOpenText
    }
  ];
  const selectedMemoryReset =
    selectedMemoryTab === "shortTerm"
      ? {
          label: "Сбросить краткосрочную",
          ariaLabel: "Сбросить краткосрочную память",
          title: "Сбросить краткосрочную память",
          disabled: isBusy || !hasMessages
        }
      : selectedMemoryTab === "workingMemory"
        ? {
            label: "Сбросить рабочую",
            ariaLabel: "Сбросить рабочую память",
            title: "Сбросить рабочую память",
            disabled: isBusy || !hasWorkingMemoryContent(workingMemory)
          }
        : {
            label: "Сбросить долговременную",
            ariaLabel: "Сбросить долговременную память",
            title: "Сбросить долговременную память",
            disabled: isBusy || !hasLongTermMemoryContent(longTermMemory)
          };

  return (
    <main className="app-shell">
      <div className="workspace">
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
            {(memoryTokens > 0 || !memoryTokensExact) && (
              <div className="context-meter-total context-meter-total--secondary">
                {memoryTokensExact
                  ? `Фоновая память: ${formatNumber(memoryTokens)} ток`
                  : `Фоновая память: ${formatNumber(memoryTokens)}+ ток`}
              </div>
            )}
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

        <aside className="memory-panel" aria-label="Memory inspector">
          <header className="memory-header">
            <div className="memory-header-copy">
              <h2>Память</h2>
              <span>Краткосрочная, рабочая и долговременная память показаны отдельно.</span>
            </div>
            <button
              className="memory-reset-button"
              type="button"
              onClick={resetSelectedMemory}
              disabled={selectedMemoryReset.disabled}
              aria-label={selectedMemoryReset.ariaLabel}
              title={selectedMemoryReset.title}
            >
              <RefreshCw size={15} strokeWidth={2.2} />
              <span>{selectedMemoryReset.label}</span>
            </button>
          </header>

          <div className="memory-tabs" role="tablist" aria-label="Слои памяти">
            {memoryTabButtons.map((tab) => {
              const Icon = tab.icon;

              return (
                <button
                  key={tab.id}
                  className={`memory-tab ${selectedMemoryTab === tab.id ? "is-active" : ""}`}
                  type="button"
                  role="tab"
                  aria-selected={selectedMemoryTab === tab.id}
                  onClick={() => setSelectedMemoryTab(tab.id)}
                >
                  <Icon size={14} strokeWidth={2.2} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          <div className="memory-body">
            {selectedMemoryTab === "shortTerm" && (
              <section className="memory-section" aria-label="Краткосрочная память">
                <div className="memory-stats">
                  <div>
                    <span>Сообщения</span>
                    <strong>{shortTermMemory.messageCount}</strong>
                  </div>
                  <div>
                    <span>Пользователь</span>
                    <strong>{shortTermMemory.userMessageCount}</strong>
                  </div>
                  <div>
                    <span>Ассистент</span>
                    <strong>{shortTermMemory.assistantMessageCount}</strong>
                  </div>
                </div>
                <div className="memory-preview-list">
                  {shortTermMemory.latestPreviews.length > 0 ? (
                    shortTermMemory.latestPreviews.map((preview) => (
                      <article key={preview.id} className="memory-preview-item">
                        <div className="memory-preview-meta">
                          <span className={`memory-role memory-role--${preview.role}`}>{preview.role}</span>
                          <span>
                            {preview.attachmentNames.length > 0
                              ? preview.attachmentNames.join(", ")
                              : "без вложений"}
                          </span>
                        </div>
                        <p>{preview.content || "Пустое сообщение"}</p>
                      </article>
                    ))
                  ) : (
                    <div className="memory-empty">Пока нет короткой истории.</div>
                  )}
                </div>
                <div className="memory-updated">Обновлено: {shortTermMemory.updatedAt || "н/д"}</div>
              </section>
            )}

            {selectedMemoryTab === "workingMemory" && (
              <section className="memory-section" aria-label="Рабочая память">
                <div className="memory-field">
                  <span>Название</span>
                  <strong>{workingMemory.title || "нет"}</strong>
                </div>
                <div className="memory-field">
                  <span>Цель</span>
                  <p>{workingMemory.goal || "нет"}</p>
                </div>
                <div className="memory-field">
                  <span>Статус</span>
                  <p>{workingMemory.status || "нет"}</p>
                </div>
                <div className="memory-group">
                  <span>Ограничения</span>
                  <div className="memory-chip-row">
                    {workingMemory.constraints.length > 0 ? (
                      workingMemory.constraints.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Решения</span>
                  <div className="memory-chip-row">
                    {workingMemory.decisions.length > 0 ? (
                      workingMemory.decisions.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Факты задачи</span>
                  <div className="memory-chip-row">
                    {workingMemory.taskFacts.length > 0 ? (
                      workingMemory.taskFacts.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Файлы</span>
                  <div className="memory-chip-row">
                    {workingMemory.relevantFiles.length > 0 ? (
                      workingMemory.relevantFiles.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Открытые вопросы</span>
                  <div className="memory-chip-row">
                    {workingMemory.openQuestions.length > 0 ? (
                      workingMemory.openQuestions.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Следующие шаги</span>
                  <div className="memory-chip-row">
                    {workingMemory.nextSteps.length > 0 ? (
                      workingMemory.nextSteps.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-updated">Обновлено: {workingMemory.updatedAt || "н/д"}</div>
              </section>
            )}

            {selectedMemoryTab === "longTermMemory" && (
              <section className="memory-section" aria-label="Долговременная память">
                <div className="memory-group">
                  <span>Факты профиля</span>
                  <div className="memory-chip-row">
                    {longTermMemory.profileFacts.length > 0 ? (
                      longTermMemory.profileFacts.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Предпочтения</span>
                  <div className="memory-chip-row">
                    {longTermMemory.preferences.length > 0 ? (
                      longTermMemory.preferences.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Решения</span>
                  <div className="memory-chip-row">
                    {longTermMemory.decisions.length > 0 ? (
                      longTermMemory.decisions.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-group">
                  <span>Знания</span>
                  <div className="memory-chip-row">
                    {longTermMemory.knowledge.length > 0 ? (
                      longTermMemory.knowledge.map((item) => (
                        <span key={item} className="memory-chip">
                          {item}
                        </span>
                      ))
                    ) : (
                      <span className="memory-empty">нет</span>
                    )}
                  </div>
                </div>
                <div className="memory-updated">Обновлено: {longTermMemory.updatedAt || "н/д"}</div>
              </section>
            )}
          </div>

          {memoryUpdateError && (
            <div className="memory-error" role="status">
              Память не обновилась: {memoryUpdateError}
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
