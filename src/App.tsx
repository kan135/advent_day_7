import { ExternalLink, Github, Paperclip, Play, RefreshCw, Send, Trash2, X } from "lucide-react";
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

type GitHubRepoContext = {
  owner: string;
  repo: string;
  fullName: string;
  description: string | null;
  htmlUrl: string;
  stars: number;
  forks: number;
  openIssues: number;
  language: string | null;
  defaultBranch: string;
  visibility: "public" | "private" | "internal";
  private: boolean;
  updatedAt: string;
  pushedAt: string;
};

type UiMessage = {
  id: string;
  role: Role;
  content: string;
  attachments?: UiAttachment[];
  inputTokens?: number | null;
  meta?: ResponseMeta;
  githubContext?: GitHubRepoContext;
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
  updatedAt?: string;
};

type McpToolsResponse = {
  connected: boolean;
  tools: Array<{
    name: string;
    title: string | null;
    description: string | null;
    inputSchema: Record<string, unknown> | null;
    outputSchema: Record<string, unknown> | null;
  }>;
};

type McpGitHubRepoResponse = {
  context: GitHubRepoContext;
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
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

function formatGithubContextLine(context: NonNullable<UiMessage["githubContext"]>) {
  const stats = [
    `★ ${formatNumber(context.stars)}`,
    `forks ${formatNumber(context.forks)}`,
    `issues ${formatNumber(context.openIssues)}`
  ];

  if (context.language) {
    stats.push(context.language);
  }

  stats.push(context.defaultBranch);

  return stats.join(" · ");
}

function formatToolInputParams(tool: McpToolsResponse["tools"][number]) {
  const schema = isRecord(tool.inputSchema) ? tool.inputSchema : null;
  const properties = schema && isRecord(schema.properties) ? schema.properties : null;

  if (properties) {
    const names = Object.keys(properties).filter((name) => name.trim().length > 0);

    if (names.length > 0) {
      return names.join(", ");
    }
  }

  if (tool.name === "github_get_repo") {
    return "owner, repo";
  }

  return "н/д";
}

function formatGithubRepoPreview(context: GitHubRepoContext) {
  return [
    { label: "fullName", value: context.fullName },
    { label: "description", value: context.description ?? "нет" },
    { label: "stars", value: formatNumber(context.stars) },
    { label: "forks", value: formatNumber(context.forks) },
    { label: "openIssues", value: formatNumber(context.openIssues) },
    { label: "language", value: context.language ?? "нет" },
    { label: "defaultBranch", value: context.defaultBranch },
    { label: "visibility", value: context.visibility },
    { label: "htmlUrl", value: context.htmlUrl }
  ];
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
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [githubContextEnabled, setGithubContextEnabled] = useState(false);
  const [githubOwner, setGithubOwner] = useState("");
  const [githubRepo, setGithubRepo] = useState("");
  const [mcpToolsStatus, setMcpToolsStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [mcpToolsError, setMcpToolsError] = useState<string | null>(null);
  const [mcpToolsConnected, setMcpToolsConnected] = useState(false);
  const [mcpTools, setMcpTools] = useState<McpToolsResponse["tools"]>([]);
  const [isMcpToolsLoading, setIsMcpToolsLoading] = useState(false);
  const [githubRepoPreview, setGithubRepoPreview] = useState<GitHubRepoContext | null>(null);
  const [githubRepoPreviewStatus, setGithubRepoPreviewStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [githubRepoPreviewError, setGithubRepoPreviewError] = useState<string | null>(null);
  const [isGithubRepoPreviewLoading, setIsGithubRepoPreviewLoading] = useState(false);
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

  async function checkMcpTools() {
    if (isMcpToolsLoading) {
      return;
    }

    setIsMcpToolsLoading(true);
    setMcpToolsStatus("loading");
    setMcpToolsError(null);

    try {
      const response = await requestJson<McpToolsResponse>(
        "/api/mcp/tools",
        {},
        "Не удалось проверить MCP tools."
      );

      setMcpTools(response.tools);
      setMcpToolsConnected(response.connected);
      setMcpToolsStatus("ready");
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось проверить MCP tools.";

      setMcpTools([]);
      setMcpToolsConnected(false);
      setMcpToolsStatus("error");
      setMcpToolsError(message);
    } finally {
      setIsMcpToolsLoading(false);
    }
  }

  async function callGithubRepoTool() {
    if (isGithubRepoPreviewLoading) {
      return;
    }

    const owner = githubOwner.trim();
    const repo = githubRepo.trim();

    setIsGithubRepoPreviewLoading(true);
    setGithubRepoPreviewStatus("loading");
    setGithubRepoPreviewError(null);

    try {
      const response = await requestJson<McpGitHubRepoResponse>(
        "/api/mcp/github-repo",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({ owner, repo })
        },
        "Не удалось вызвать github_get_repo."
      );

      setGithubRepoPreview(response.context);
      setGithubRepoPreviewStatus("ready");
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось вызвать github_get_repo.";

      setGithubRepoPreview(null);
      setGithubRepoPreviewStatus("error");
      setGithubRepoPreviewError(message);
    } finally {
      setIsGithubRepoPreviewLoading(false);
    }
  }

  async function sendMessage(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();

    const content = draft.trim();
    const attachment = selectedAttachment;
    const githubRepoInput = githubContextEnabled
      ? {
          owner: githubOwner.trim(),
          repo: githubRepo.trim()
        }
      : undefined;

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
            attachments: attachment ? [attachment] : [],
            githubRepo: githubRepoInput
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
                {message.githubContext && (
                  <a
                    className="github-context-chip"
                    href={message.githubContext.htmlUrl}
                    target="_blank"
                    rel="noreferrer"
                    title={message.githubContext.description ?? message.githubContext.fullName}
                  >
                    <Github size={14} strokeWidth={2.1} />
                    <span className="github-context-chip-name">{message.githubContext.fullName}</span>
                    <span className="github-context-chip-meta">
                      {formatGithubContextLine(message.githubContext)}
                    </span>
                  </a>
                )}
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

        <div className="github-context-panel">
          <div className="github-context-toolbar">
            <label className="github-context-toggle">
              <input
                type="checkbox"
                checked={githubContextEnabled}
                onChange={(event) => setGithubContextEnabled(event.target.checked)}
                disabled={isBusy}
              />
              <span>добавить GitHub-контекст</span>
            </label>
            <button
              className="github-context-action"
              type="button"
              onClick={checkMcpTools}
              disabled={isMcpToolsLoading}
              aria-label="Проверить MCP tools"
              title="Проверить MCP tools"
            >
              <RefreshCw size={15} strokeWidth={2.2} />
              <span>{isMcpToolsLoading ? "Проверка..." : "Проверить MCP tools"}</span>
            </button>
          </div>

          <div className="github-context-fields">
            <input
              className="github-context-input"
              type="text"
              value={githubOwner}
              onChange={(event) => setGithubOwner(event.target.value)}
              placeholder="owner"
              spellCheck={false}
              autoCapitalize="off"
              autoComplete="off"
              disabled={isBusy || isGithubRepoPreviewLoading}
              aria-label="GitHub owner"
            />
            <input
              className="github-context-input"
              type="text"
              value={githubRepo}
              onChange={(event) => setGithubRepo(event.target.value)}
              placeholder="repo"
              spellCheck={false}
              autoCapitalize="off"
              autoComplete="off"
              disabled={isBusy || isGithubRepoPreviewLoading}
              aria-label="GitHub repository"
            />
            <button
              className="github-context-action github-context-action--primary"
              type="button"
              onClick={callGithubRepoTool}
              disabled={isGithubRepoPreviewLoading || !githubOwner.trim() || !githubRepo.trim()}
              aria-label="Вызвать github_get_repo"
              title="Вызвать github_get_repo"
            >
              <Play size={15} strokeWidth={2.2} />
              <span>{isGithubRepoPreviewLoading ? "Вызов..." : "Вызвать github_get_repo"}</span>
            </button>
          </div>

          <div className={`github-context-status ${mcpToolsStatus}`}>
            {mcpToolsStatus === "ready"
              ? `${mcpToolsConnected ? "connected" : "disconnected"} · ${
                  mcpTools.length
                    ? mcpTools
                        .map((tool) =>
                          tool.inputSchema ? `${tool.name} (${formatToolInputParams(tool)})` : tool.name
                        )
                        .join(", ")
                    : "нет tools"
                }`
              : mcpToolsStatus === "loading"
                ? "MCP tools: проверка..."
                : mcpToolsStatus === "error"
                  ? `MCP tools: ${mcpToolsError ?? "ошибка"}`
                  : "MCP tools: нажмите кнопку проверки"}
          </div>

          {mcpToolsStatus === "ready" && mcpTools.length > 0 && (
            <div className="github-tools-list" aria-label="MCP tools list">
              {mcpTools.map((tool) => (
                <div key={tool.name} className="github-tool-row">
                  <div className="github-tool-heading">
                    <span className="github-tool-name">{tool.name}</span>
                    {tool.title && <span className="github-tool-title">{tool.title}</span>}
                  </div>
                  {tool.description && <div className="github-tool-description">{tool.description}</div>}
                  <div className="github-tool-inputs">inputs: {formatToolInputParams(tool)}</div>
                </div>
              ))}
            </div>
          )}

          {(githubRepoPreviewStatus === "ready" || githubRepoPreviewStatus === "error") && (
            <div
              className={`github-repo-preview ${
                githubRepoPreviewStatus === "error" ? "error" : "ready"
              }`}
              aria-live="polite"
            >
              {githubRepoPreviewStatus === "error" ? (
                <div className="github-repo-preview-error">
                  <span className="github-repo-preview-label">result</span>
                  <span className="github-repo-preview-value">{githubRepoPreviewError}</span>
                </div>
              ) : githubRepoPreview ? (
                <>
                  <div className="github-repo-preview-header">
                    <span className="github-repo-preview-label">result</span>
                    <a
                      className="github-repo-preview-link"
                      href={githubRepoPreview.htmlUrl}
                      target="_blank"
                      rel="noreferrer"
                      title={githubRepoPreview.htmlUrl}
                    >
                      <span>{githubRepoPreview.fullName}</span>
                      <ExternalLink size={13} strokeWidth={2.1} />
                    </a>
                  </div>
                  <dl className="github-repo-preview-grid">
                    {formatGithubRepoPreview(githubRepoPreview).map((item) => (
                      <div key={item.label} className="github-repo-preview-row">
                        <dt>{item.label}</dt>
                        <dd>{item.label === "htmlUrl" ? <a href={item.value} target="_blank" rel="noreferrer">{item.value}</a> : item.value}</dd>
                      </div>
                    ))}
                  </dl>
                </>
              ) : null}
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
