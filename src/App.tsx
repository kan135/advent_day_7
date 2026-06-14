import { Send, Trash2 } from "lucide-react";
import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";

type ResponseMeta = {
  latencyMs: number;
  promptTokens: number | null;
  completionTokens: number | null;
  totalTokens: number | null;
  contextTokens: number | null;
  contextWindowTokens: number | null;
  model: string;
};

type ContextSummary = {
  content: string;
  summarizedMessageCount: number;
  updatedAt: string;
};

type UiMessage = {
  id: string;
  role: Role;
  content: string;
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
  contextWindowTokens: number | null;
  contextSummary?: ContextSummary;
  updatedAt?: string;
};

const LEGACY_STORAGE_KEY = "deepseek-telegram-chat:messages";
const USER_ID_STORAGE_KEY = "deepseek-telegram-chat:user-id";
const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;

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

function formatSummaryUpdatedAt(updatedAt: string) {
  const date = new Date(updatedAt);

  if (Number.isNaN(date.getTime())) {
    return "дата обновления: н/д";
  }

  return new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit"
  }).format(date);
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
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [contextSummary, setContextSummary] = useState<ContextSummary | null>(null);
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const hasMessages = messages.length > 0;
  const isBusy = isSending || isLoadingHistory;

  function applyChatState(state: StoredChatState) {
    setMessages(state.messages);
    setContextTokens(state.contextTokens);
    setContextTokensExact(state.contextTokensExact);
    setConversationTokens(state.conversationTokens);
    setConversationTokensExact(state.conversationTokensExact);
    setContextWindowTokens(state.contextWindowTokens);
    setContextSummary(state.contextSummary ?? null);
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

  async function sendMessage(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();

    const content = draft.trim();
    if (!content || isBusy) {
      return;
    }

    const userMessage: UiMessage = {
      id: createId(),
      role: "user",
      content
    };

    setDraft("");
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
            content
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
      contextWindowTokens,
      contextSummary: contextSummary ?? undefined
    };

    setMessages([]);
    setContextTokens(0);
    setContextTokensExact(true);
    setConversationTokens(0);
    setConversationTokensExact(true);
    setContextSummary(null);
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
          {contextSummary && (
            <section className="context-summary" aria-label="Сводка контекста">
              <div className="context-summary-header">
                <div className="context-summary-title">Сводка контекста</div>
                <div className="context-summary-meta">
                  <span>{formatSummaryUpdatedAt(contextSummary.updatedAt)}</span>
                  <span>{contextSummary.summarizedMessageCount} сообщ.</span>
                </div>
              </div>
              <div className="context-summary-body">{contextSummary.content}</div>
            </section>
          )}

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
                <div className="message-text">{message.content}</div>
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
            className="send-button"
            type="submit"
            disabled={!draft.trim() || isBusy}
            aria-label="Отправить сообщение"
            title="Отправить сообщение"
          >
            <Send size={20} strokeWidth={2.3} />
          </button>
        </form>
      </section>
    </main>
  );
}
