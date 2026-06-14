import { Bookmark, GitBranch, Paperclip, Send, SlidersHorizontal, Trash2, X } from "lucide-react";
import { ChangeEvent, FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";
type StrategyName = "sliding-window" | "sticky-facts" | "branching";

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

type BranchSummary = {
  messageCount: number;
  updatedAt: string;
};

type HealthResponse = {
  model: string;
  configured: boolean;
  contextWindowTokens: number | null;
};

type StoredChatState = {
  messages: UiMessage[];
  facts: Record<string, string>;
  strategy: StrategyName;
  activeBranchId: string | null;
  branches: Record<string, BranchSummary>;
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
const CONTEXT_MESSAGE_WINDOW = 5;
const STRATEGY_OPTIONS: Array<{
  id: StrategyName;
  label: string;
  title: string;
  description: string;
  icon: typeof SlidersHorizontal;
}> = [
  {
    id: "sliding-window",
    label: "Sliding Window",
    title: "Sliding Window",
    description: "Последние 5 сообщений",
    icon: SlidersHorizontal
  },
  {
    id: "sticky-facts",
    label: "Sticky Facts",
    title: "Sticky Facts",
    description: "Факты + последние 5 сообщений",
    icon: Bookmark
  },
  {
    id: "branching",
    label: "Branching",
    title: "Branching",
    description: "Ветки после checkpoint",
    icon: GitBranch
  }
];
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

function parseQuestionnaireFactKey(key: string) {
  const match = key.match(/^(question|answer)_(\d+)$/i);

  if (!match) {
    return null;
  }

  return {
    kind: match[1].toLowerCase() as "question" | "answer",
    index: Number(match[2])
  };
}

function buildStickyFactGroups(facts: Record<string, string>) {
  const generalEntries: Array<[string, string]> = [];
  const questionnaireMap = new Map<number, { question: string; answer: string }>();

  for (const [key, value] of Object.entries(facts)) {
    const questionnaireKey = parseQuestionnaireFactKey(key);

    if (!questionnaireKey) {
      generalEntries.push([key, value]);
      continue;
    }

    const existing = questionnaireMap.get(questionnaireKey.index) ?? {
      question: "",
      answer: ""
    };

    existing[questionnaireKey.kind] = value;
    questionnaireMap.set(questionnaireKey.index, existing);
  }

  const questionnairePairs = Array.from(questionnaireMap.entries())
    .sort(([leftIndex], [rightIndex]) => leftIndex - rightIndex)
    .map(([index, pair]) => ({
      index,
      question: pair.question,
      answer: pair.answer
    }));

  return {
    generalEntries,
    questionnairePairs
  };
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
        facts: {},
        strategy: "sliding-window",
        activeBranchId: null,
        branches: {},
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
        facts: {},
        strategy: "sliding-window",
        activeBranchId: null,
        branches: {},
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

function getStrategyMeta(strategy: StrategyName) {
  return STRATEGY_OPTIONS.find((option) => option.id === strategy) ?? STRATEGY_OPTIONS[0];
}

function createEmptyUiState(
  strategy: StrategyName,
  nextContextWindowTokens: number | null = DEFAULT_CONTEXT_WINDOW_TOKENS
): StoredChatState {
  return {
    messages: [],
    facts: {},
    strategy,
    activeBranchId: null,
    branches: {},
    contextTokens: 0,
    contextTokensExact: true,
    conversationTokens: 0,
    conversationTokensExact: true,
    contextWindowTokens: nextContextWindowTokens
  };
}

function isStrategyName(value: unknown): value is StrategyName {
  return value === "sliding-window" || value === "sticky-facts" || value === "branching";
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
  const [facts, setFacts] = useState<Record<string, string>>({});
  const [strategy, setStrategy] = useState<StrategyName>("sliding-window");
  const [activeBranchId, setActiveBranchId] = useState<string | null>(null);
  const [branches, setBranches] = useState<Record<string, BranchSummary>>({});
  const [contextTokens, setContextTokens] = useState(0);
  const [contextTokensExact, setContextTokensExact] = useState(true);
  const [conversationTokens, setConversationTokens] = useState(0);
  const [conversationTokensExact, setConversationTokensExact] = useState(true);
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [isMutatingState, setIsMutatingState] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const attachmentInputRef = useRef<HTMLInputElement | null>(null);
  const attachmentSelectionIdRef = useRef(0);

  const hasMessages = messages.length > 0;
  const isBusy = isSending || isLoadingHistory || isMutatingState;

  function applyChatState(state: StoredChatState) {
    setMessages(state.messages);
    setFacts(state.facts ?? {});
    setStrategy(isStrategyName(state.strategy) ? state.strategy : "sliding-window");
    setActiveBranchId(state.activeBranchId);
    setBranches(state.branches ?? {});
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

  function captureUiState() {
    return {
      messages,
      facts,
      strategy,
      activeBranchId,
      branches,
      contextTokens,
      contextTokensExact,
      conversationTokens,
      conversationTokensExact,
      contextWindowTokens,
      draft,
      selectedAttachment
    };
  }

  function restoreUiState(snapshot: ReturnType<typeof captureUiState>) {
    setMessages(snapshot.messages);
    setFacts(snapshot.facts);
    setStrategy(snapshot.strategy);
    setActiveBranchId(snapshot.activeBranchId);
    setBranches(snapshot.branches);
    setContextTokens(snapshot.contextTokens);
    setContextTokensExact(snapshot.contextTokensExact);
    setConversationTokens(snapshot.conversationTokens);
    setConversationTokensExact(snapshot.conversationTokensExact);
    setContextWindowTokens(snapshot.contextWindowTokens);
    setDraft(snapshot.draft);
    setSelectedAttachment(snapshot.selectedAttachment);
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
    const snapshot = captureUiState();

    setDraft("");
    setSelectedAttachment(null);
    setError(null);
    setMessages((current) => {
      const nextMessages = [...current, userMessage];
      return strategy === "sliding-window" ? nextMessages.slice(-CONTEXT_MESSAGE_WINDOW) : nextMessages;
    });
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
      restoreUiState(snapshot);
      inputRef.current?.focus();
    } finally {
      setIsSending(false);
    }
  }

  async function switchStrategy(nextStrategy: StrategyName) {
    if (nextStrategy === strategy || isBusy) {
      return;
    }

    const confirmed = window.confirm(
      "Сменить стратегию и очистить чат с текущим контекстом?"
    );
    if (!confirmed) {
      return;
    }

    const snapshot = captureUiState();
    const emptyState = createEmptyUiState(nextStrategy, contextWindowTokens);

    setIsMutatingState(true);
    setError(null);
    applyChatState(emptyState);
    setDraft("");
    setSelectedAttachment(null);
    if (attachmentInputRef.current) {
      attachmentInputRef.current.value = "";
    }
    attachmentSelectionIdRef.current += 1;

    try {
      const chatState = await requestJson<StoredChatState>(
        "/api/strategy",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            strategy: nextStrategy
          })
        },
        "Не удалось сменить стратегию."
      );

      applyChatState(chatState);
      inputRef.current?.focus();
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось сменить стратегию.";

      restoreUiState(snapshot);
      setError(message);
    } finally {
      setIsMutatingState(false);
    }
  }

  async function createBranchCheckpoint() {
    if (strategy !== "branching" || isBusy || Object.keys(branches).length > 0) {
      return;
    }

    setIsMutatingState(true);
    setError(null);

    try {
      const chatState = await requestJson<StoredChatState>(
        "/api/branch/checkpoint",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId
          })
        },
        "Не удалось создать branch checkpoint."
      );

      applyChatState(chatState);
      inputRef.current?.focus();
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось создать branch checkpoint.";

      setError(message);
    } finally {
      setIsMutatingState(false);
    }
  }

  async function switchBranch(branchId: string) {
    if (strategy !== "branching" || branchId === activeBranchId || isBusy) {
      return;
    }

    setIsMutatingState(true);
    setError(null);

    try {
      const chatState = await requestJson<StoredChatState>(
        "/api/branch/active",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            branchId
          })
        },
        "Не удалось переключить ветку."
      );

      applyChatState(chatState);
      inputRef.current?.focus();
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось переключить ветку.";

      setError(message);
    } finally {
      setIsMutatingState(false);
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

    const snapshot = captureUiState();
    const emptyState = createEmptyUiState(strategy, contextWindowTokens);

    setIsMutatingState(true);
    applyChatState(emptyState);
    setDraft("");
    setSelectedAttachment(null);
    if (attachmentInputRef.current) {
      attachmentInputRef.current.value = "";
    }
    attachmentSelectionIdRef.current += 1;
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

      restoreUiState(snapshot);
      setError(message);
    } finally {
      setIsMutatingState(false);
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
  const activeStrategyMeta = getStrategyMeta(strategy);
  const branchIds = Object.keys(branches).sort();
  const hasBranchCheckpoint = branchIds.length > 0;
  const activeBranchSummary = activeBranchId ? branches[activeBranchId] ?? null : null;
  const stickyFactGroups = buildStickyFactGroups(facts);

  return (
    <main className="app-shell">
      <section className="chat-panel" aria-label="DeepSeek chat">
        <header className="chat-header">
          <div className="chat-avatar" aria-hidden="true">
            D
          </div>
          <div className="chat-title">
            <h1>DeepSeek</h1>
            <span>
              {isLoadingHistory
                ? "загрузка истории..."
                : isSending
                  ? "печатает..."
                  : activeStrategyMeta.title}
            </span>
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

        <div className="strategy-selector" role="tablist" aria-label="Стратегии контекста">
          {STRATEGY_OPTIONS.map((option) => {
            const Icon = option.icon;
            const isActive = strategy === option.id;

            return (
              <button
                key={option.id}
                className={`strategy-card${isActive ? " is-active" : ""}`}
                type="button"
                onClick={() => void switchStrategy(option.id)}
                disabled={isBusy}
                aria-pressed={isActive}
                aria-label={`${option.label}: ${option.description}`}
                title={`${option.title} · ${option.description}`}
              >
                <span className="strategy-card-icon" aria-hidden="true">
                  <Icon size={18} strokeWidth={2.15} />
                </span>
                <span className="strategy-card-copy">
                  <span className="strategy-card-title">{option.title}</span>
                  <span className="strategy-card-description">{option.description}</span>
                </span>
              </button>
            );
          })}
        </div>

        {strategy === "branching" && (
          <div className="branch-controls" aria-label="Управление ветками">
            {!hasBranchCheckpoint ? (
              <button
                className="branch-action"
                type="button"
                onClick={() => void createBranchCheckpoint()}
                disabled={isBusy || !hasMessages}
                aria-label="Создать checkpoint"
                title="Создать checkpoint"
              >
                <GitBranch size={16} strokeWidth={2.2} />
                <span>Создать checkpoint</span>
              </button>
            ) : (
              <>
                <div className="branch-list" role="tablist" aria-label="Активная ветка">
                  {branchIds.map((branchId) => {
                    const branch = branches[branchId];
                    const isActive = branchId === activeBranchId;

                    return (
                      <button
                        key={branchId}
                        className={`branch-chip${isActive ? " is-active" : ""}`}
                        type="button"
                        onClick={() => void switchBranch(branchId)}
                        disabled={isBusy || isActive}
                        aria-pressed={isActive}
                        aria-label={`Переключить на ${branchId}`}
                        title={`${branchId} · ${branch.messageCount} сообщений`}
                      >
                        <GitBranch size={14} strokeWidth={2.2} />
                        <span>{branchId}</span>
                        <span className="branch-chip-meta">{branch.messageCount}</span>
                      </button>
                    );
                  })}
                </div>
                <div className="branch-status">
                  {activeBranchId ? `Активная ветка: ${activeBranchId}` : "Checkpoint не создан"}
                  {activeBranchSummary ? ` · ${activeBranchSummary.messageCount} сообщений` : ""}
                </div>
              </>
            )}
          </div>
        )}

        {strategy === "sticky-facts" && (
          <div className="facts-panel" aria-label="Сохраненные sticky facts">
            <div className="facts-panel-header">
              <span>Память Sticky Facts</span>
              <span>Отправляются вместе с последними 5 сообщениями</span>
            </div>
            {stickyFactGroups.generalEntries.length > 0 ||
            stickyFactGroups.questionnairePairs.length > 0 ? (
              <div className="facts-sections">
                {stickyFactGroups.generalEntries.length > 0 && (
                  <section className="facts-section">
                    <div className="facts-section-title">Общие факты</div>
                    <div className="facts-list">
                      {stickyFactGroups.generalEntries.map(([key, value]) => (
                        <div className="fact-row" key={key}>
                          <span className="fact-key">{key}</span>
                          <span className="fact-value">{value}</span>
                        </div>
                      ))}
                    </div>
                  </section>
                )}

                {stickyFactGroups.questionnairePairs.length > 0 && (
                  <section className="facts-section">
                    <div className="facts-section-title">Опросник</div>
                    <div className="fact-pairs">
                      {stickyFactGroups.questionnairePairs.map((pair) => (
                        <div className="fact-pair" key={pair.index}>
                          <div className="fact-pair-title">Вопрос {pair.index}</div>
                          <div className="fact-pair-body">
                            <div className="fact-pair-line">
                              <span className="fact-pair-label">Q</span>
                              <span className="fact-pair-text">{pair.question || "—"}</span>
                            </div>
                            <div className="fact-pair-line">
                              <span className="fact-pair-label">A</span>
                              <span className="fact-pair-text">{pair.answer || "—"}</span>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </section>
                )}
              </div>
            ) : (
              <div className="facts-empty">Фактов пока нет</div>
            )}
          </div>
        )}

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
    </main>
  );
}
