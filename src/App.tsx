import { Github, Paperclip, Play, RefreshCw, Send, Square, Trash2, X } from "lucide-react";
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
  origin?: string;
  summaryJobId?: string;
  summaryRunId?: string;
  repo?: string;
  branch?: string;
  commitCount?: number;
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
  contextWindowTokens: number | null;
  updatedAt?: string;
};

type GithubCommitJob = {
  id: string;
  owner: string;
  repo: string;
  branch: string;
  intervalMinutes: number;
  lastSeenSha: string | null;
  nextRunAt: string;
  lastRunAt: string | null;
};

type GithubCommitRun = {
  id: string;
  status: "success" | "skipped" | "error";
  newCommitCount: number;
  startedAt: string;
  finishedAt: string;
  skippedReason?: string;
  error?: string;
};

type GithubCommitSummary = {
  id: string;
  commitCount: number;
  createdAt: string;
  text: string;
};

type GithubCommitReport = {
  job: GithubCommitJob;
  runs: GithubCommitRun[];
  summaries: GithubCommitSummary[];
  latestSummary: GithubCommitSummary | null;
  reportText: string;
};

type GithubCommitJobResponse = {
  job: GithubCommitJob;
  immediateRun: GithubCommitReport | null;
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

    if (message.meta?.origin === "github_commit_summary") {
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

    if (message.meta?.origin === "github_commit_summary") {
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

function formatDateTime(value: string | null | undefined) {
  if (!value) {
    return "н/д";
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "н/д";
  }

  return new Intl.DateTimeFormat("ru-RU", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit"
  }).format(date);
}

function formatRunStatus(run: GithubCommitRun | undefined) {
  if (!run) {
    return "запусков нет";
  }

  if (run.status === "success") {
    return `success · ${formatNumber(run.newCommitCount)} комм.`;
  }

  if (run.status === "skipped") {
    return "skipped · новых коммитов нет";
  }

  return `error · ${run.error ?? "ошибка GitHub API"}`;
}

function formatUserMeta(inputTokens: number | null | undefined) {
  if (typeof inputTokens === "number") {
    return `сообщение ~${formatNumber(inputTokens)} ток`;
  }

  return "сообщение: н/д";
}

function formatAssistantMeta(meta: ResponseMeta) {
  if (meta.origin === "github_commit_summary") {
    const repo = meta.repo ?? "GitHub";
    const branch = meta.branch ? ` · ${meta.branch}` : "";
    const count = typeof meta.commitCount === "number" ? ` · ${meta.commitCount} комм.` : "";
    return `GitHub auto-summary · ${repo}${branch}${count}`;
  }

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
  const [contextWindowTokens, setContextWindowTokens] = useState<number | null>(
    DEFAULT_CONTEXT_WINDOW_TOKENS
  );
  const [model, setModel] = useState("deepseek-v4-flash");
  const [draft, setDraft] = useState("");
  const [selectedAttachment, setSelectedAttachment] = useState<UiAttachment | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [githubOwner, setGithubOwner] = useState("kan135");
  const [githubRepo, setGithubRepo] = useState("advent_day_7");
  const [githubReport, setGithubReport] = useState<GithubCommitReport | null>(null);
  const [githubJobId, setGithubJobId] = useState<string | null>(null);
  const [isGithubBusy, setIsGithubBusy] = useState(false);
  const [githubError, setGithubError] = useState<string | null>(null);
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
    if (isBusy) {
      return;
    }

    let isCurrent = true;

    async function refreshHistory() {
      try {
        const chatState = await requestJson<StoredChatState>(
          `/api/history?userId=${encodeURIComponent(userId)}`,
          {},
          "Не удалось обновить историю чата."
        );

        if (isCurrent) {
          applyChatState(chatState);
        }
      } catch {
        // Keep the current UI when background refresh fails.
      }
    }

    void refreshHistory();
    const intervalId = window.setInterval(() => {
      void refreshHistory();
    }, 20_000);

    return () => {
      isCurrent = false;
      window.clearInterval(intervalId);
    };
  }, [userId, isBusy]);

  useEffect(() => {
    if (!githubJobId || isGithubBusy) {
      return;
    }

    let isCurrent = true;
    const activeJobId = githubJobId;

    async function refreshReport() {
      try {
        const query = new URLSearchParams({
          jobId: activeJobId
        });
        const report = await requestJson<GithubCommitReport>(
          `/api/github-commits/report?${query.toString()}`,
          {},
          "Не удалось получить GitHub report."
        );

        if (isCurrent) {
          setGithubReport(report);
        }
      } catch {
        // Keep the current monitor state when a background refresh fails.
      }
    }

    const intervalId = window.setInterval(() => {
      void refreshReport();
    }, 10_000);

    return () => {
      isCurrent = false;
      window.clearInterval(intervalId);
    };
  }, [githubJobId, isGithubBusy]);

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
        .find((message) => message.role === "assistant" && message.meta?.model);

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

  async function refreshChatHistory() {
    const chatState = await requestJson<StoredChatState>(
      `/api/history?userId=${encodeURIComponent(userId)}`,
      {},
      "Не удалось обновить историю чата."
    );
    applyChatState(chatState);
  }

  async function refreshGithubMonitor(jobIdOverride?: string) {
    const query = new URLSearchParams();
    const targetJobId = jobIdOverride ?? githubJobId;

    if (targetJobId) {
      query.set("jobId", targetJobId);
    } else {
      query.set("owner", githubOwner.trim());
      query.set("repo", githubRepo.trim());
    }

    const report = await requestJson<GithubCommitReport>(
      `/api/github-commits/report?${query.toString()}`,
      {},
      "Не удалось получить GitHub report."
    );
    setGithubReport(report);
    setGithubJobId(report.job.id);
  }

  async function scheduleGithubMonitor() {
    const owner = githubOwner.trim();
    const repo = githubRepo.trim();

    if (!owner || !repo || isGithubBusy) {
      return;
    }

    setIsGithubBusy(true);
    setGithubError(null);

    try {
      const result = await requestJson<GithubCommitJobResponse>(
        "/api/github-commits/jobs",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            owner,
            repo,
            intervalMinutes: 1,
            runImmediately: true
          })
        },
        "Не удалось запустить GitHub monitor."
      );

      setGithubJobId(result.job.id);
      setGithubReport(result.immediateRun ?? {
        job: result.job,
        runs: [],
        summaries: [],
        latestSummary: null,
        reportText: ""
      });
      await refreshChatHistory();
    } catch (caughtError) {
      setGithubError(caughtError instanceof Error ? caughtError.message : "Не удалось запустить GitHub monitor.");
    } finally {
      setIsGithubBusy(false);
    }
  }

  async function runGithubMonitorNow() {
    if (!githubJobId || isGithubBusy) {
      return;
    }

    setIsGithubBusy(true);
    setGithubError(null);

    try {
      const report = await requestJson<GithubCommitReport>(
        `/api/github-commits/jobs/${encodeURIComponent(githubJobId)}/run`,
        {
          method: "POST"
        },
        "Не удалось выполнить GitHub monitor."
      );
      setGithubReport(report);
      await refreshChatHistory();
    } catch (caughtError) {
      setGithubError(caughtError instanceof Error ? caughtError.message : "Не удалось выполнить GitHub monitor.");
    } finally {
      setIsGithubBusy(false);
    }
  }

  async function updateGithubReport() {
    if (isGithubBusy) {
      return;
    }

    setIsGithubBusy(true);
    setGithubError(null);

    try {
      await refreshGithubMonitor();
    } catch (caughtError) {
      setGithubError(caughtError instanceof Error ? caughtError.message : "Не удалось получить GitHub report.");
    } finally {
      setIsGithubBusy(false);
    }
  }

  async function stopGithubMonitor() {
    if (!githubJobId || isGithubBusy) {
      return;
    }

    setIsGithubBusy(true);
    setGithubError(null);

    try {
      await requestJson<{ ok: boolean }>(
        `/api/github-commits/jobs/${encodeURIComponent(githubJobId)}`,
        {
          method: "DELETE"
        },
        "Не удалось остановить GitHub monitor."
      );
      setGithubJobId(null);
      setGithubReport(null);
    } catch (caughtError) {
      setGithubError(caughtError instanceof Error ? caughtError.message : "Не удалось остановить GitHub monitor.");
    } finally {
      setIsGithubBusy(false);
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
  const latestGithubRun = githubReport?.runs[0];
  const githubMonitorLabel = githubReport
    ? `${githubReport.job.owner}/${githubReport.job.repo} · ${githubReport.job.branch}`
    : `${githubOwner.trim() || "owner"}/${githubRepo.trim() || "repo"}`;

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

        <section className="github-monitor" aria-label="GitHub commit monitor">
          <div className="github-monitor-title">
            <Github size={17} strokeWidth={2.2} />
            <span>GitHub commits</span>
            <strong>{githubMonitorLabel}</strong>
          </div>
          <div className="github-monitor-controls">
            <label className="github-field">
              <span>Owner</span>
              <input
                value={githubOwner}
                onChange={(event) => setGithubOwner(event.target.value)}
                disabled={isGithubBusy || Boolean(githubJobId)}
                spellCheck={false}
              />
            </label>
            <label className="github-field">
              <span>Repo</span>
              <input
                value={githubRepo}
                onChange={(event) => setGithubRepo(event.target.value)}
                disabled={isGithubBusy || Boolean(githubJobId)}
                spellCheck={false}
              />
            </label>
            <div className="github-actions">
              <button
                className="github-action-button github-action-button--primary"
                type="button"
                onClick={scheduleGithubMonitor}
                disabled={isGithubBusy || Boolean(githubJobId) || !githubOwner.trim() || !githubRepo.trim()}
                title="Start"
              >
                <Play size={15} strokeWidth={2.4} />
                <span>Start</span>
              </button>
              <button
                className="github-action-button"
                type="button"
                onClick={runGithubMonitorNow}
                disabled={isGithubBusy || !githubJobId}
                title="Run now"
              >
                <RefreshCw size={15} strokeWidth={2.4} />
                <span>Run now</span>
              </button>
              <button
                className="github-action-button"
                type="button"
                onClick={updateGithubReport}
                disabled={isGithubBusy || (!githubJobId && (!githubOwner.trim() || !githubRepo.trim()))}
                title="Report"
              >
                <RefreshCw size={15} strokeWidth={2.4} />
                <span>Report</span>
              </button>
              <button
                className="github-action-button"
                type="button"
                onClick={stopGithubMonitor}
                disabled={isGithubBusy || !githubJobId}
                title="Stop"
              >
                <Square size={14} strokeWidth={2.4} />
                <span>Stop</span>
              </button>
            </div>
          </div>
          <div className="github-monitor-status">
            <span>Job: {githubJobId ? githubJobId : "not scheduled"}</span>
            <span>Last: {formatRunStatus(latestGithubRun)}</span>
            <span>Next: {formatDateTime(githubReport?.job.nextRunAt)}</span>
            <span>Summaries: {formatNumber(githubReport?.summaries.length ?? 0)}</span>
          </div>
          {githubError && (
            <div className="github-monitor-error" role="alert">
              {githubError}
            </div>
          )}
        </section>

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
                  <div
                    className="message-meta"
                    title={
                      message.meta.origin === "github_commit_summary"
                        ? `Job: ${message.meta.summaryJobId ?? "n/a"}`
                        : `Модель: ${message.meta.model}`
                    }
                  >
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
