import {
  ArrowRight,
  Check,
  PencilLine,
  Paperclip,
  Send,
  Trash2,
  UserRound,
  X
} from "lucide-react";
import { ChangeEvent, FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";

type UserProfile = {
  name: string;
  communicationStyle: string;
  blockedTopics: string;
  answerFormat: string;
  occupation: string;
};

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

type HealthResponse = {
  model: string;
  configured: boolean;
  contextWindowTokens: number | null;
};

type StoredChatState = {
  messages: UiMessage[];
  profile: UserProfile | null;
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt?: string;
};

type ProfileField = keyof UserProfile;

type ProfileQuestion = {
  field: ProfileField;
  label: string;
  placeholder: string;
  rows: number;
};

const LEGACY_STORAGE_KEY = "deepseek-telegram-chat:messages";
const USER_ID_STORAGE_KEY = "deepseek-telegram-chat:user-id";
const DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000;
const PROFILE_QUESTIONS: ProfileQuestion[] = [
  {
    field: "name",
    label: "Имя",
    placeholder: "Как к вам обращаться?",
    rows: 1
  },
  {
    field: "communicationStyle",
    label: "Стиль общения",
    placeholder: "Например: кратко, спокойно, с подробными пояснениями",
    rows: 3
  },
  {
    field: "blockedTopics",
    label: "Нежелательные темы для обсуждения",
    placeholder: "Например: нет, политика, здоровье",
    rows: 3
  },
  {
    field: "answerFormat",
    label: "Какой формат ответов вам удобнее?",
    placeholder: "Например: списки, короткие блоки, таблицы",
    rows: 3
  },
  {
    field: "occupation",
    label: "Сфера деятельности",
    placeholder: "Например: разработка, маркетинг, финансы",
    rows: 2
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

function createEmptyProfile(): UserProfile {
  return {
    name: "",
    communicationStyle: "",
    blockedTopics: "",
    answerFormat: "",
    occupation: ""
  };
}

function normalizeProfile(profile: UserProfile) {
  return {
    name: profile.name.trim(),
    communicationStyle: profile.communicationStyle.trim(),
    blockedTopics: profile.blockedTopics.trim(),
    answerFormat: profile.answerFormat.trim(),
    occupation: profile.occupation.trim()
  };
}

function isFilledProfile(profile: UserProfile) {
  return PROFILE_QUESTIONS.every(({ field }) => profile[field].trim().length > 0);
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
        profile: null,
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
      profile: null,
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
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [profileDraft, setProfileDraft] = useState<UserProfile>(createEmptyProfile());
  const [isEditingProfile, setIsEditingProfile] = useState(false);
  const [questionnaireStep, setQuestionnaireStep] = useState(0);
  const [questionnaireDraft, setQuestionnaireDraft] = useState<UserProfile>(createEmptyProfile());
  const [questionnaireAnswer, setQuestionnaireAnswer] = useState("");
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
  const [isSavingProfile, setIsSavingProfile] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const questionnaireInputRef = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null);
  const attachmentInputRef = useRef<HTMLInputElement | null>(null);
  const attachmentSelectionIdRef = useRef(0);

  const activeProfile = profile && isFilledProfile(profile) ? profile : null;
  const hasMessages = messages.length > 0;
  const isProfileReady = activeProfile !== null;
  const isBusy = isSending || isSavingProfile || isLoadingHistory;
  const canClearConversation = Boolean(activeProfile);
  const currentQuestion = PROFILE_QUESTIONS[questionnaireStep];
  const questionnaireProgress = `${questionnaireStep + 1}/${PROFILE_QUESTIONS.length}`;
  const questionnaireProgressWidth = `${((questionnaireStep + 1) / PROFILE_QUESTIONS.length) * 100}%`;
  const questionnaireSubmitDisabled = questionnaireAnswer.trim().length === 0 || isBusy;
  const profileFormValid = isFilledProfile(profileDraft);
  const chatPanelTitle = isProfileReady ? "DeepSeek" : "Профиль пользователя";
  const chatPanelSubtitle = isProfileReady
    ? isLoadingHistory
      ? "загрузка истории..."
      : isSending
        ? "печатает..."
        : "API chat"
    : `обязательный опрос ${questionnaireProgress}`;

  function resetQuestionnaire() {
    setQuestionnaireStep(0);
    setQuestionnaireDraft(createEmptyProfile());
    setQuestionnaireAnswer("");
  }

  function applyChatState(state: StoredChatState) {
    const nextProfile = state.profile && isFilledProfile(state.profile) ? state.profile : null;

    setMessages(state.messages);
    setContextTokens(state.contextTokens);
    setContextTokensExact(state.contextTokensExact);
    setConversationTokens(state.conversationTokens);
    setConversationTokensExact(state.conversationTokensExact);
    setContextWindowTokens(state.contextWindowTokens);
    setProfile(nextProfile);

    if (nextProfile) {
      if (!isEditingProfile) {
        setProfileDraft(nextProfile);
      }
      resetQuestionnaire();
    } else {
      setIsEditingProfile(false);
      setProfileDraft(createEmptyProfile());
      resetQuestionnaire();
    }
  }

  async function saveProfile(nextProfile: UserProfile) {
    const normalizedProfile = normalizeProfile(nextProfile);

    if (!isFilledProfile(normalizedProfile) || isBusy) {
      return;
    }

    setIsSavingProfile(true);
    setError(null);

    try {
      const chatState = await requestJson<StoredChatState>(
        "/api/profile",
        {
          method: "PUT",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            userId,
            profile: normalizedProfile
          })
        },
        "Не удалось сохранить профиль."
      );

      applyChatState(chatState);
      setProfileDraft(chatState.profile ?? normalizedProfile);
      setIsEditingProfile(false);
      window.setTimeout(() => {
        inputRef.current?.focus();
      }, 0);
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Не удалось сохранить профиль.";

      setError(message);
    } finally {
      setIsSavingProfile(false);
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
    if (isProfileReady && !isEditingProfile && !isLoadingHistory) {
      inputRef.current?.focus();
    }
  }, [isProfileReady, isEditingProfile, isLoadingHistory]);

  useEffect(() => {
    if (!isProfileReady && !isLoadingHistory) {
      window.setTimeout(() => {
        questionnaireInputRef.current?.focus();
      }, 0);
    }
  }, [isProfileReady, isLoadingHistory]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isSending, isLoadingHistory]);

  async function handleAttachmentChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0] ?? null;
    const requestId = attachmentSelectionIdRef.current + 1;
    attachmentSelectionIdRef.current = requestId;

    input.value = "";

    if (!file || isBusy || !isProfileReady) {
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
    if (isBusy || !isProfileReady) {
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

    if (!isProfileReady || ((!content && !attachment) || isBusy)) {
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

  function handleQuestionnaireKeyDown(event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) {
    if (event.key !== "Enter") {
      return;
    }

    if (questionnaireStepState.rows > 1 && !event.ctrlKey && !event.metaKey) {
      return;
    }

    event.preventDefault();
    void handleQuestionnaireSubmit();
  }

  async function handleQuestionnaireSubmit() {
    const answer = questionnaireAnswer.trim();

    if (!answer || isBusy) {
      return;
    }

    const field = currentQuestion.field;
    const nextDraft = {
      ...questionnaireDraft,
      [field]: answer
    };

    if (questionnaireStep === PROFILE_QUESTIONS.length - 1) {
      await saveProfile(nextDraft);
      return;
    }

    setQuestionnaireDraft(nextDraft);
    setQuestionnaireStep((current) => current + 1);
    setQuestionnaireAnswer("");
    window.setTimeout(() => {
      questionnaireInputRef.current?.focus();
    }, 0);
  }

  function handleQuestionnaireFormSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void handleQuestionnaireSubmit();
  }

  function beginProfileEdit() {
    if (!activeProfile || isBusy) {
      return;
    }

    setError(null);
    setProfileDraft(activeProfile);
    setIsEditingProfile(true);
  }

  function cancelProfileEdit() {
    if (isBusy) {
      return;
    }

    setProfileDraft(activeProfile ?? createEmptyProfile());
    setIsEditingProfile(false);
  }

  function updateProfileDraft(field: ProfileField, value: string) {
    setProfileDraft((current) => ({
      ...current,
      [field]: value
    }));
  }

  async function handleProfileSave(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    await saveProfile(profileDraft);
  }

  async function clearMessages() {
    if (!canClearConversation || isBusy) {
      return;
    }

    const confirmed = window.confirm("Очистить чат и сбросить контекст?");
    if (!confirmed) {
      return;
    }

    const previousState: StoredChatState = {
      messages,
      profile,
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
    setSelectedAttachment(null);
    setDraft("");
    setProfile(null);
    setProfileDraft(createEmptyProfile());
    setIsEditingProfile(false);
    resetQuestionnaire();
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
      window.setTimeout(() => {
        questionnaireInputRef.current?.focus();
      }, 0);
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
  const questionnaireStepState = PROFILE_QUESTIONS[questionnaireStep];

  return (
    <main className={`app-shell${isProfileReady ? " app-shell--with-profile" : ""}`}>
      <section className="chat-panel" aria-label={isProfileReady ? "DeepSeek chat" : "Профиль пользователя"}>
        <header className="chat-header">
          <div className="chat-avatar" aria-hidden="true">
            {isProfileReady ? "D" : questionnaireProgress}
          </div>
          <div className="chat-title">
            <h1>{chatPanelTitle}</h1>
            <span>{chatPanelSubtitle}</span>
          </div>
          {isProfileReady ? (
            <button
              className="icon-button"
              type="button"
              onClick={clearMessages}
              disabled={!canClearConversation || isBusy}
              aria-label="Очистить сообщения"
              title="Очистить сообщения"
            >
              <Trash2 size={19} strokeWidth={2.1} />
            </button>
          ) : null}
        </header>

        {!isProfileReady ? (
          <form className="questionnaire" onSubmit={handleQuestionnaireFormSubmit}>
            <div className="questionnaire-progress" aria-label="Прогресс анкеты">
              <div className="questionnaire-progress-row">
                <span>Шаг</span>
                <span>{questionnaireProgress}</span>
              </div>
              <div className="questionnaire-progress-track">
                <div
                  className="questionnaire-progress-fill"
                  style={{ width: questionnaireProgressWidth }}
                />
              </div>
            </div>

            <div className="questionnaire-body">
              <label className="questionnaire-label" htmlFor="questionnaire-answer">
                {questionnaireStepState.label}
              </label>
              <div className="questionnaire-hint">
                Ответ обязателен. Для нежелательных тем можно написать «нет».
              </div>
              {questionnaireStepState.rows === 1 ? (
                <input
                  ref={(node) => {
                    questionnaireInputRef.current = node;
                  }}
                  id="questionnaire-answer"
                  className="questionnaire-input"
                  type="text"
                  value={questionnaireAnswer}
                  onChange={(event) => setQuestionnaireAnswer(event.target.value)}
                  onKeyDown={handleQuestionnaireKeyDown}
                  placeholder={questionnaireStepState.placeholder}
                  disabled={isBusy}
                  autoComplete="off"
                />
              ) : (
                <textarea
                  ref={(node) => {
                    questionnaireInputRef.current = node;
                  }}
                  id="questionnaire-answer"
                  className="questionnaire-input questionnaire-input--multiline"
                  value={questionnaireAnswer}
                  onChange={(event) => setQuestionnaireAnswer(event.target.value)}
                  onKeyDown={handleQuestionnaireKeyDown}
                  placeholder={questionnaireStepState.placeholder}
                  rows={questionnaireStepState.rows}
                  disabled={isBusy}
                />
              )}
            </div>

            <div className="questionnaire-actions">
              <button className="send-button questionnaire-button" type="submit" disabled={questionnaireSubmitDisabled}>
                <ArrowRight size={20} strokeWidth={2.3} />
                <span>{questionnaireStep === PROFILE_QUESTIONS.length - 1 ? "Сохранить профиль" : "Далее"}</span>
              </button>
            </div>
          </form>
        ) : (
          <>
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
                            <span className="attachment-chip-size">
                              {formatAttachmentSize(attachment.size)}
                            </span>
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
                  <span className="attachment-chip-size">
                    {formatAttachmentSize(selectedAttachment.size)}
                  </span>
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
          </>
        )}

        {error && (
          <div className="error-bar" role="alert">
            {error}
          </div>
        )}
      </section>

      {isProfileReady && activeProfile && (
        <aside className="profile-panel" aria-label="Профиль пользователя">
          <div className="profile-panel-header">
            <div className="profile-panel-title">
              <UserRound size={18} strokeWidth={2.2} />
              <div>
                <h2>Профиль пользователя</h2>
                <span>{isEditingProfile ? "редактирование" : "активен для всех запросов"}</span>
              </div>
            </div>
            {isEditingProfile ? (
              <div className="profile-panel-actions">
                <button
                  className="icon-button profile-panel-action"
                  type="button"
                  onClick={cancelProfileEdit}
                  disabled={isBusy}
                  aria-label="Отменить редактирование"
                  title="Отменить редактирование"
                >
                  <X size={18} strokeWidth={2.4} />
                </button>
              </div>
            ) : (
              <button
                className="icon-button profile-panel-action"
                type="button"
                onClick={beginProfileEdit}
                disabled={isBusy}
                aria-label="Редактировать профиль"
                title="Редактировать профиль"
              >
                <PencilLine size={18} strokeWidth={2.2} />
              </button>
            )}
          </div>

          {isEditingProfile ? (
            <form className="profile-form" onSubmit={handleProfileSave}>
              {PROFILE_QUESTIONS.map((question) => (
                <label key={question.field} className="profile-field">
                  <span className="profile-field-label">{question.label}</span>
                  {question.rows === 1 ? (
                    <input
                      className="profile-field-input"
                      type="text"
                      value={profileDraft[question.field]}
                      onChange={(event) => updateProfileDraft(question.field, event.target.value)}
                      disabled={isBusy}
                    />
                  ) : (
                    <textarea
                      className="profile-field-input profile-field-input--multiline"
                      value={profileDraft[question.field]}
                      onChange={(event) => updateProfileDraft(question.field, event.target.value)}
                      rows={question.rows}
                      disabled={isBusy}
                    />
                  )}
                </label>
              ))}

              <div className="profile-form-actions">
                <button className="send-button" type="submit" disabled={!profileFormValid || isBusy}>
                  <Check size={20} strokeWidth={2.3} />
                  <span>Сохранить</span>
                </button>
              </div>
            </form>
          ) : (
            <div className="profile-summary">
              {PROFILE_QUESTIONS.map((question) => (
                <div key={question.field} className="profile-summary-row">
                  <div className="profile-summary-label">{question.label}</div>
                  <div className="profile-summary-value">{activeProfile[question.field]}</div>
                </div>
              ))}
            </div>
          )}
        </aside>
      )}
    </main>
  );
}
