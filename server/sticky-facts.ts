const STICKY_FACT_GENERAL_KEYS = [
  "project_brief",
  "workflow_state",
  "requirements",
  "questionnaire_progress",
  "pending_next_step"
] as const;
const STICKY_FACT_GENERAL_KEY_SET = new Set<string>(STICKY_FACT_GENERAL_KEYS);
const STICKY_FACT_FORBIDDEN_KEY_PATTERNS = [
  /^answered_questions$/i,
  /^answered_questions_\d+$/i,
  /^q\d+_answer$/i,
  /^q\d+$/i
];
const STICKY_FACT_KEY_PATTERN = /^(question|answer)_(\d+)$/i;

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function stripJsonCodeFence(content: string) {
  const trimmed = content.trim();

  if (trimmed.startsWith("```")) {
    const withoutFence = trimmed.replace(/^```(?:json)?\s*/i, "").replace(/```\s*$/, "");
    return withoutFence.trim();
  }

  return trimmed;
}

function isForbiddenStickyFactKey(key: string) {
  return STICKY_FACT_FORBIDDEN_KEY_PATTERNS.some((pattern) => pattern.test(key));
}

function normalizeStickyFactKey(key: string) {
  const normalizedKey = key.trim();

  if (!normalizedKey || isForbiddenStickyFactKey(normalizedKey)) {
    return null;
  }

  const lowerKey = normalizedKey.toLowerCase();

  if (STICKY_FACT_GENERAL_KEY_SET.has(lowerKey)) {
    return lowerKey;
  }

  const questionnaireMatch = normalizedKey.match(STICKY_FACT_KEY_PATTERN);

  if (questionnaireMatch) {
    return `${questionnaireMatch[1].toLowerCase()}_${questionnaireMatch[2]}`;
  }

  return normalizedKey;
}

function getStickyFactSortRank(key: string) {
  const generalIndex = STICKY_FACT_GENERAL_KEYS.indexOf(key as (typeof STICKY_FACT_GENERAL_KEYS)[number]);

  if (generalIndex >= 0) {
    return {
      group: 0,
      primary: generalIndex,
      secondary: 0
    };
  }

  const questionnaireMatch = key.match(STICKY_FACT_KEY_PATTERN);

  if (questionnaireMatch) {
    return {
      group: 1,
      primary: Number(questionnaireMatch[2]),
      secondary: questionnaireMatch[1].toLowerCase() === "question" ? 0 : 1
    };
  }

  return {
    group: 2,
    primary: 0,
    secondary: 0
  };
}

function isBareStickyFactAnswerValue(value: unknown) {
  if (typeof value !== "string") {
    return false;
  }

  const normalized = value.trim().toLowerCase();

  if (!normalized) {
    return false;
  }

  return /^[a-z]$/.test(normalized) || normalized === "yes" || normalized === "no" || normalized === "да" || normalized === "нет";
}

export function hasForbiddenStickyFactKeys(value: Record<string, unknown>) {
  return Object.keys(value).some(isForbiddenStickyFactKey);
}

export function hasBareStickyFactAnswers(value: Record<string, unknown>) {
  return Object.entries(value).some(([key, rawValue]) => {
    const normalizedKey = normalizeStickyFactKey(key);

    if (!normalizedKey || !/^answer_\d+$/i.test(normalizedKey)) {
      return false;
    }

    return isBareStickyFactAnswerValue(rawValue);
  });
}

export function normalizeStickyFacts(value: unknown) {
  if (!isRecord(value)) {
    return {};
  }

  const orderedEntries: Array<[string, string]> = [];

  for (const [key, rawValue] of Object.entries(value)) {
    const normalizedKey = normalizeStickyFactKey(key);

    if (!normalizedKey) {
      continue;
    }

    const normalizedValue =
      typeof rawValue === "string"
        ? rawValue.trim()
        : typeof rawValue === "number" || typeof rawValue === "boolean"
          ? String(rawValue)
          : "";

    if (!normalizedValue) {
      continue;
    }

    orderedEntries.push([normalizedKey, normalizedValue]);
  }

  orderedEntries.sort((left, right) => {
    const leftRank = getStickyFactSortRank(left[0]);
    const rightRank = getStickyFactSortRank(right[0]);

    if (leftRank.group !== rightRank.group) {
      return leftRank.group - rightRank.group;
    }

    if (leftRank.primary !== rightRank.primary) {
      return leftRank.primary - rightRank.primary;
    }

    if (leftRank.secondary !== rightRank.secondary) {
      return leftRank.secondary - rightRank.secondary;
    }

    return left[0].localeCompare(right[0]);
  });

  return Object.fromEntries(orderedEntries);
}

export function parseFactsJsonPayload(content: string) {
  const normalized = stripJsonCodeFence(content);
  const parsed = JSON.parse(normalized);

  if (!isRecord(parsed)) {
    throw new Error("DeepSeek returned facts in an invalid format.");
  }

  return parsed;
}
