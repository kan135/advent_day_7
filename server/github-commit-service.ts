import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

type UserChatState = {
  messages: Array<{
    id: string;
    role: "user" | "assistant";
    content: string;
    attachments?: Array<{
      id: string;
      name: string;
      mimeType: string;
      size: number;
      text: string;
    }>;
    inputTokens?: number | null;
    meta?: Record<string, unknown>;
  }>;
  contextTokens: number;
  contextTokensExact: boolean;
  conversationTokens: number;
  conversationTokensExact: boolean;
  contextWindowTokens: number | null;
  updatedAt: string;
};

type ChatStateAccess = {
  getUserState(userId: string): UserChatState;
  setUserState(userId: string, state: UserChatState): void;
  getMostRecentlyUpdatedUserId(): string | null;
  enqueuePersist(): Promise<void>;
};

export type GithubCommitJobInput = {
  userId?: string | null;
  owner?: string | null;
  repo?: string | null;
  branch?: string | null;
  intervalMinutes?: number | null;
  runImmediately?: boolean | null;
};

export type GithubCommitReportQuery = {
  jobId?: string | null;
  owner?: string | null;
  repo?: string | null;
};

type GithubCommit = {
  sha: string;
  shortSha: string;
  authorName: string;
  authorLogin: string | null;
  message: string;
  firstLine: string;
  htmlUrl: string | null;
  committedAt: string | null;
};

type GithubApiRepo = {
  default_branch?: string;
};

type GithubApiCommit = {
  sha?: string;
  html_url?: string;
  commit?: {
    message?: string;
    author?: {
      name?: string;
      date?: string;
    };
  };
  author?: {
    login?: string;
  } | null;
};

type SchedulerJob = {
  id: string;
  userId: string;
  owner: string;
  repo: string;
  branch: string;
  intervalMinutes: number;
  runImmediately: boolean;
  lastSeenSha: string | null;
  nextRunAt: string;
  lastRunAt: string | null;
  createdAt: string;
  updatedAt: string;
};

type SchedulerRun = {
  id: string;
  jobId: string;
  startedAt: string;
  finishedAt: string;
  status: "success" | "skipped" | "error";
  newCommitCount: number;
  previousLastSeenSha: string | null;
  nextLastSeenSha: string | null;
  summaryId: string | null;
  skippedReason?: string;
  error?: string;
};

type SchedulerSummary = {
  id: string;
  jobId: string;
  userId: string;
  owner: string;
  repo: string;
  branch: string;
  createdAt: string;
  runId: string;
  commitCount: number;
  commitShas: string[];
  text: string;
  appendedToChat: boolean;
};

type SchedulerState = {
  version: 1;
  jobs: Record<string, SchedulerJob>;
  runs: Record<string, SchedulerRun[]>;
  summaries: Record<string, SchedulerSummary[]>;
};

type GithubCommitServiceOptions = ChatStateAccess & {
  dataDir: string;
  gitRemotePath: string;
  githubApiBaseUrl: string;
  githubToken?: string | null;
  maxGitHubCommitsPages?: number;
};

type GithubCommitReport = {
  job: SchedulerJob;
  runs: SchedulerRun[];
  summaries: SchedulerSummary[];
  latestSummary: SchedulerSummary | null;
  reportText: string;
};

type GithubCommitFetchResult = {
  commits: GithubCommit[];
  foundLastSeenSha: boolean;
  reachedLimit: boolean;
};

const DEFAULT_INTERVAL_MINUTES = 1;
const DEFAULT_POLL_INTERVAL_MS = 15_000;
const DEFAULT_GITHUB_COMMITS_PER_PAGE = 30;
const MAX_GITHUB_COMMITS_PAGES = 20;
const execFileAsync = promisify(execFile);

function createId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function toFiniteNumber(value: unknown, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function toPositiveNumber(value: unknown, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

function formatDate(value: string | null) {
  return value ? new Date(value).toISOString() : "н/д";
}

function formatShortSha(sha: string) {
  return sha.slice(0, 7);
}

function normalizeFirstLine(message: string) {
  return message.split(/\r?\n/)[0]?.trim() || "Без описания";
}

function parseOwnerRepo(remoteUrl: string) {
  const trimmed = remoteUrl.trim();

  const sshMatch = trimmed.match(/^git@github\.com:([^/]+)\/([^/]+?)(?:\.git)?$/);
  if (sshMatch) {
    return {
      owner: sshMatch[1],
      repo: sshMatch[2]
    };
  }

  const httpsMatch = trimmed.match(/^https?:\/\/github\.com\/([^/]+)\/([^/]+?)(?:\.git)?$/);
  if (httpsMatch) {
    return {
      owner: httpsMatch[1],
      repo: httpsMatch[2]
    };
  }

  return null;
}

async function getGitRemoteOwnerRepo(remotePath: string) {
  const { stdout } = await execFileAsync("git", ["-C", remotePath, "remote", "get-url", "origin"]);
  const parsed = parseOwnerRepo(stdout.trim());

  if (!parsed) {
    throw new Error("Не удалось определить owner/repo из git remote origin.");
  }

  return parsed;
}

function normalizeSchedulerState(value: unknown): SchedulerState {
  if (!isRecord(value)) {
    return {
      version: 1,
      jobs: {},
      runs: {},
      summaries: {}
    };
  }

  const jobs: Record<string, SchedulerJob> = {};
  if (isRecord(value.jobs)) {
    for (const [jobId, jobValue] of Object.entries(value.jobs)) {
      if (!isRecord(jobValue)) {
        continue;
      }

      const owner = typeof jobValue.owner === "string" ? jobValue.owner.trim() : "";
      const repo = typeof jobValue.repo === "string" ? jobValue.repo.trim() : "";
      const branch = typeof jobValue.branch === "string" ? jobValue.branch.trim() : "";
      const userId = typeof jobValue.userId === "string" ? jobValue.userId.trim() : "";

      if (!jobId || !owner || !repo || !branch || !userId) {
        continue;
      }

      jobs[jobId] = {
        id: jobId,
        userId,
        owner,
        repo,
        branch,
        intervalMinutes: toPositiveNumber(jobValue.intervalMinutes, DEFAULT_INTERVAL_MINUTES),
        runImmediately: typeof jobValue.runImmediately === "boolean" ? jobValue.runImmediately : true,
        lastSeenSha: typeof jobValue.lastSeenSha === "string" && jobValue.lastSeenSha.trim()
          ? jobValue.lastSeenSha
          : null,
        nextRunAt:
          typeof jobValue.nextRunAt === "string" && jobValue.nextRunAt.trim()
            ? jobValue.nextRunAt
            : new Date().toISOString(),
        lastRunAt:
          typeof jobValue.lastRunAt === "string" && jobValue.lastRunAt.trim()
            ? jobValue.lastRunAt
            : null,
        createdAt:
          typeof jobValue.createdAt === "string" && jobValue.createdAt.trim()
            ? jobValue.createdAt
            : new Date().toISOString(),
        updatedAt:
          typeof jobValue.updatedAt === "string" && jobValue.updatedAt.trim()
            ? jobValue.updatedAt
            : new Date().toISOString()
      };
    }
  }

  const runs: Record<string, SchedulerRun[]> = {};
  if (isRecord(value.runs)) {
    for (const [jobId, runList] of Object.entries(value.runs)) {
      if (!Array.isArray(runList)) {
        continue;
      }

      runs[jobId] = runList.flatMap((runValue) => {
        if (!isRecord(runValue)) {
          return [];
        }

        const runId = typeof runValue.id === "string" && runValue.id.trim() ? runValue.id : createId();
        return [
          {
            id: runId,
            jobId: typeof runValue.jobId === "string" && runValue.jobId.trim() ? runValue.jobId : jobId,
            startedAt:
              typeof runValue.startedAt === "string" && runValue.startedAt.trim()
                ? runValue.startedAt
                : new Date().toISOString(),
            finishedAt:
              typeof runValue.finishedAt === "string" && runValue.finishedAt.trim()
                ? runValue.finishedAt
                : new Date().toISOString(),
            status:
              runValue.status === "success" || runValue.status === "skipped" || runValue.status === "error"
                ? runValue.status
                : "error",
            newCommitCount: toFiniteNumber(runValue.newCommitCount, 0),
            previousLastSeenSha:
              typeof runValue.previousLastSeenSha === "string" ? runValue.previousLastSeenSha : null,
            nextLastSeenSha:
              typeof runValue.nextLastSeenSha === "string" ? runValue.nextLastSeenSha : null,
            summaryId:
              typeof runValue.summaryId === "string" && runValue.summaryId.trim()
                ? runValue.summaryId
                : null,
            skippedReason:
              typeof runValue.skippedReason === "string" && runValue.skippedReason.trim()
                ? runValue.skippedReason
                : undefined,
            error:
              typeof runValue.error === "string" && runValue.error.trim() ? runValue.error : undefined
          }
        ];
      });
    }
  }

  const summaries: Record<string, SchedulerSummary[]> = {};
  if (isRecord(value.summaries)) {
    for (const [jobId, summaryList] of Object.entries(value.summaries)) {
      if (!Array.isArray(summaryList)) {
        continue;
      }

      summaries[jobId] = summaryList.flatMap((summaryValue) => {
        if (!isRecord(summaryValue)) {
          return [];
        }

        const text = typeof summaryValue.text === "string" ? summaryValue.text.trim() : "";
        const commitShas = Array.isArray(summaryValue.commitShas)
          ? summaryValue.commitShas.flatMap((sha) => (typeof sha === "string" && sha.trim() ? [sha] : []))
          : [];

        if (!text) {
          return [];
        }

        return [
          {
            id: typeof summaryValue.id === "string" && summaryValue.id.trim() ? summaryValue.id : createId(),
            jobId: typeof summaryValue.jobId === "string" && summaryValue.jobId.trim() ? summaryValue.jobId : jobId,
            userId: typeof summaryValue.userId === "string" && summaryValue.userId.trim() ? summaryValue.userId : "",
            owner: typeof summaryValue.owner === "string" && summaryValue.owner.trim() ? summaryValue.owner : "",
            repo: typeof summaryValue.repo === "string" && summaryValue.repo.trim() ? summaryValue.repo : "",
            branch: typeof summaryValue.branch === "string" && summaryValue.branch.trim() ? summaryValue.branch : "",
            createdAt:
              typeof summaryValue.createdAt === "string" && summaryValue.createdAt.trim()
                ? summaryValue.createdAt
                : new Date().toISOString(),
            runId:
              typeof summaryValue.runId === "string" && summaryValue.runId.trim()
                ? summaryValue.runId
                : "",
            commitCount: toFiniteNumber(summaryValue.commitCount, 0),
            commitShas,
            text,
            appendedToChat: typeof summaryValue.appendedToChat === "boolean" ? summaryValue.appendedToChat : false
          }
        ];
      }).filter((summary) => Boolean(summary.userId && summary.owner && summary.repo && summary.branch && summary.runId));
    }
  }

  return {
    version: 1,
    jobs,
    runs,
    summaries
  };
}

function createSummaryText(job: SchedulerJob, commits: GithubCommit[]) {
  const header = `Сводка новых коммитов для ${job.owner}/${job.repo} (${job.branch})`;
  const lines = [
    header,
    `Новых коммитов: ${commits.length}`,
    ...commits.map((commit, index) => {
      const author = commit.authorLogin || commit.authorName;
      const message = normalizeFirstLine(commit.message);
      const date = formatDate(commit.committedAt);
      const url = commit.htmlUrl ?? "н/д";
      return `${index + 1}. ${formatShortSha(commit.sha)} · ${author} · ${date} · ${message} · ${url}`;
    })
  ];

  return lines.join("\n");
}

async function fetchJson<T>(url: string, headers: Record<string, string>): Promise<T> {
  const response = await fetch(url, { headers });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`GitHub API ${response.status}: ${body || response.statusText}`);
  }

  return (await response.json()) as T;
}

export class GithubCommitService {
  private readonly stateFile: string;
  private state: SchedulerState;
  private persistQueue: Promise<void> = Promise.resolve();
  private timer: NodeJS.Timeout | null = null;
  private runningJobs = new Set<string>();

  constructor(private readonly options: GithubCommitServiceOptions) {
    this.stateFile = join(options.dataDir, "github-commit-scheduler.json");
    this.state = {
      version: 1,
      jobs: {},
      runs: {},
      summaries: {}
    };
  }

  async init() {
    this.state = await this.loadState();
    await this.removeDuplicateJobs();
    this.startLoop();
  }

  stop() {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  async createJob(input: GithubCommitJobInput) {
    const ownerRepo = await this.resolveOwnerRepo(input.owner, input.repo);
    const branch = await this.resolveBranch(ownerRepo.owner, ownerRepo.repo, input.branch);
    const userId = this.resolveUserId(input.userId);
    const intervalMinutes = toPositiveNumber(input.intervalMinutes, DEFAULT_INTERVAL_MINUTES);
    const runImmediately = input.runImmediately !== false;
    const now = new Date().toISOString();

    this.deleteMatchingJobs({
      userId,
      owner: ownerRepo.owner,
      repo: ownerRepo.repo,
      branch
    });

    const job: SchedulerJob = {
      id: createId(),
      userId,
      owner: ownerRepo.owner,
      repo: ownerRepo.repo,
      branch,
      intervalMinutes,
      runImmediately,
      lastSeenSha: null,
      nextRunAt: new Date(Date.now() + intervalMinutes * 60_000).toISOString(),
      lastRunAt: null,
      createdAt: now,
      updatedAt: now
    };

    this.state.jobs[job.id] = job;
    this.state.runs[job.id] = [];
    this.state.summaries[job.id] = [];
    await this.persist();

    let immediateRunResult: GithubCommitReport | null = null;
    if (runImmediately) {
      immediateRunResult = await this.runJob(job.id);
    }

    return {
      job: this.state.jobs[job.id],
      immediateRunResult
    };
  }

  async runJob(jobId: string) {
    const job = this.state.jobs[jobId];
    if (!job) {
      throw new Error("Job not found.");
    }

    if (this.runningJobs.has(jobId)) {
      return this.buildReport(jobId);
    }

    this.runningJobs.add(jobId);

    const startedAt = new Date().toISOString();
    const previousLastSeenSha = job.lastSeenSha;
    const runId = createId();

    try {
      const fetchResult = await this.fetchNewCommits(job);
      const commits = fetchResult.commits;
      const finishedAt = new Date().toISOString();

      if (job.lastSeenSha !== null && fetchResult.reachedLimit && !fetchResult.foundLastSeenSha) {
        const run: SchedulerRun = {
          id: runId,
          jobId,
          startedAt,
          finishedAt,
          status: "error",
          newCommitCount: 0,
          previousLastSeenSha,
          nextLastSeenSha: previousLastSeenSha,
          summaryId: null,
          error: "GitHub pagination cap was reached before lastSeenSha was found."
        };

        this.pushRun(jobId, run);
        this.updateJob(jobId, {
          lastRunAt: finishedAt,
          nextRunAt: new Date(Date.now() + job.intervalMinutes * 60_000).toISOString()
        });
        await this.persist();
        return this.buildReport(jobId);
      }

      if (commits.length === 0) {
        const summaryId = createId();
        const summaryText = createSummaryText(job, commits);
        const summary: SchedulerSummary = {
          id: summaryId,
          jobId,
          userId: job.userId,
          owner: job.owner,
          repo: job.repo,
          branch: job.branch,
          createdAt: finishedAt,
          runId,
          commitCount: 0,
          commitShas: [],
          text: summaryText,
          appendedToChat: false
        };
        const run: SchedulerRun = {
          id: runId,
          jobId,
          startedAt,
          finishedAt,
          status: "skipped",
          newCommitCount: 0,
          previousLastSeenSha,
          nextLastSeenSha: previousLastSeenSha,
          summaryId,
          skippedReason: "Новых коммитов не найдено."
        };

        this.pushSummary(jobId, summary);
        this.appendSummaryToChat(job.userId, summary);
        this.pushRun(jobId, run);
        this.updateJob(jobId, {
          lastRunAt: finishedAt,
          nextRunAt: new Date(Date.now() + job.intervalMinutes * 60_000).toISOString()
        });
        await this.persist();
        return this.buildReport(jobId);
      }

      const summaryId = createId();
      const summaryText = createSummaryText(job, commits);
      const summary: SchedulerSummary = {
        id: summaryId,
        jobId,
        userId: job.userId,
        owner: job.owner,
        repo: job.repo,
        branch: job.branch,
        createdAt: finishedAt,
        runId,
        commitCount: commits.length,
        commitShas: commits.map((commit) => commit.sha),
        text: summaryText,
        appendedToChat: false
      };

      this.pushSummary(jobId, summary);
      this.appendSummaryToChat(job.userId, summary);
      this.updateJob(jobId, {
        lastSeenSha:
          previousLastSeenSha === null || fetchResult.foundLastSeenSha
            ? commits[0]?.sha ?? previousLastSeenSha
            : previousLastSeenSha,
        lastRunAt: finishedAt,
        nextRunAt: new Date(Date.now() + job.intervalMinutes * 60_000).toISOString()
      });

      const run: SchedulerRun = {
        id: runId,
        jobId,
        startedAt,
        finishedAt,
        status: "success",
        newCommitCount: commits.length,
        previousLastSeenSha,
        nextLastSeenSha: commits[0]?.sha ?? previousLastSeenSha,
        summaryId
      };
      this.pushRun(jobId, run);
      await this.persist();
      return this.buildReport(jobId);
    } catch (error) {
      const finishedAt = new Date().toISOString();
      const run: SchedulerRun = {
        id: runId,
        jobId,
        startedAt,
        finishedAt,
        status: "error",
        newCommitCount: 0,
        previousLastSeenSha,
        nextLastSeenSha: previousLastSeenSha,
        summaryId: null,
        error: error instanceof Error ? error.message : "Unknown scheduler error."
      };

      this.pushRun(jobId, run);
      this.updateJob(jobId, {
        lastRunAt: finishedAt,
        nextRunAt: new Date(Date.now() + job.intervalMinutes * 60_000).toISOString()
      });
      await this.persist();
      throw error;
    } finally {
      this.runningJobs.delete(jobId);
    }
  }

  async deleteJob(jobId: string) {
    if (!this.state.jobs[jobId]) {
      return false;
    }

    this.deleteJobState(jobId);
    await this.persist();
    return true;
  }

  getReport(query: GithubCommitReportQuery) {
    const job = this.resolveJobForReport(query);
    if (!job) {
      return null;
    }

    return this.buildReport(job.id);
  }

  async runDueJobs() {
    const now = Date.now();
    const dueJobs = Object.values(this.state.jobs).filter((job) => Date.parse(job.nextRunAt) <= now);

    for (const job of dueJobs) {
      try {
        await this.runJob(job.id);
      } catch {
        // Error is already recorded in state; continue with other jobs.
      }
    }
  }

  private async loadState() {
    try {
      const raw = await readFile(this.stateFile, "utf8");
      return normalizeSchedulerState(JSON.parse(raw));
    } catch {
      return {
        version: 1 as const,
        jobs: {},
        runs: {},
        summaries: {}
      };
    }
  }

  private async removeDuplicateJobs() {
    const newestByKey = new Map<string, SchedulerJob>();
    const duplicateJobIds: string[] = [];

    for (const job of Object.values(this.state.jobs)) {
      const key = this.createJobKey(job);
      const existing = newestByKey.get(key);

      if (!existing) {
        newestByKey.set(key, job);
        continue;
      }

      if (Date.parse(job.updatedAt) > Date.parse(existing.updatedAt)) {
        duplicateJobIds.push(existing.id);
        newestByKey.set(key, job);
      } else {
        duplicateJobIds.push(job.id);
      }
    }

    if (duplicateJobIds.length === 0) {
      return;
    }

    for (const jobId of duplicateJobIds) {
      this.deleteJobState(jobId);
    }

    await this.persist();
  }

  private createJobKey(job: Pick<SchedulerJob, "userId" | "owner" | "repo" | "branch">) {
    return [job.userId, job.owner, job.repo, job.branch].join("\u0000");
  }

  private deleteMatchingJobs(target: Pick<SchedulerJob, "userId" | "owner" | "repo" | "branch">) {
    const targetKey = this.createJobKey(target);

    for (const job of Object.values(this.state.jobs)) {
      if (this.createJobKey(job) === targetKey) {
        this.deleteJobState(job.id);
      }
    }
  }

  private deleteJobState(jobId: string) {
    delete this.state.jobs[jobId];
    delete this.state.runs[jobId];
    delete this.state.summaries[jobId];
    this.runningJobs.delete(jobId);
  }

  private async persist() {
    this.persistQueue = this.persistQueue.then(async () => {
      await mkdir(this.options.dataDir, { recursive: true });
      const tmpFile = `${this.stateFile}.tmp`;
      await writeFile(tmpFile, `${JSON.stringify(this.state, null, 2)}\n`, "utf8");
      await rename(tmpFile, this.stateFile);
    }, async () => {
      await mkdir(this.options.dataDir, { recursive: true });
      const tmpFile = `${this.stateFile}.tmp`;
      await writeFile(tmpFile, `${JSON.stringify(this.state, null, 2)}\n`, "utf8");
      await rename(tmpFile, this.stateFile);
    });

    return this.persistQueue;
  }

  private startLoop() {
    if (this.timer) {
      return;
    }

    this.timer = setInterval(() => {
      void this.runDueJobs();
    }, DEFAULT_POLL_INTERVAL_MS);
    this.timer.unref?.();
  }

  private resolveJobForReport(query: GithubCommitReportQuery) {
    if (query.jobId && this.state.jobs[query.jobId]) {
      return this.state.jobs[query.jobId];
    }

    if (query.owner && query.repo) {
      const matchingJobs = Object.values(this.state.jobs).filter(
        (job) => job.owner === query.owner && job.repo === query.repo
      );

      if (matchingJobs.length === 0) {
        return null;
      }

      return matchingJobs.sort((left, right) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt))[0] ?? null;
    }

    return null;
  }

  private buildReport(jobId: string): GithubCommitReport {
    const job = this.state.jobs[jobId];
    if (!job) {
      throw new Error("Job not found.");
    }

    const runs = [...(this.state.runs[jobId] ?? [])].sort((left, right) => Date.parse(right.startedAt) - Date.parse(left.startedAt));
    const summaries = [...(this.state.summaries[jobId] ?? [])].sort(
      (left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt)
    );
    const latestSummary = summaries[0] ?? null;
    const reportLines = [
      `Отчет по ${job.owner}/${job.repo} (${job.branch})`,
      `Интервал: ${job.intervalMinutes} мин.`,
      `Последний успешный SHA: ${job.lastSeenSha ?? "н/д"}`,
      `Последний запуск: ${job.lastRunAt ?? "н/д"}`,
      `Следующий запуск: ${job.nextRunAt}`,
      `Запусков: ${runs.length}`,
      `Сводок: ${summaries.length}`
    ];

    if (latestSummary) {
      reportLines.push("", "Последняя сводка:", latestSummary.text);
    }

    return {
      job,
      runs,
      summaries,
      latestSummary,
      reportText: reportLines.join("\n")
    };
  }

  private pushRun(jobId: string, run: SchedulerRun) {
    const runs = this.state.runs[jobId] ?? [];
    runs.unshift(run);
    this.state.runs[jobId] = runs.slice(0, 50);
  }

  private pushSummary(jobId: string, summary: SchedulerSummary) {
    const summaries = this.state.summaries[jobId] ?? [];
    summaries.unshift(summary);
    this.state.summaries[jobId] = summaries.slice(0, 50);
  }

  private updateJob(jobId: string, patch: Partial<Pick<SchedulerJob, "lastSeenSha" | "lastRunAt" | "nextRunAt">>) {
    const current = this.state.jobs[jobId];
    if (!current) {
      return;
    }

    this.state.jobs[jobId] = {
      ...current,
      ...patch,
      updatedAt: new Date().toISOString()
    };
  }

  private resolveUserId(inputUserId: string | null | undefined) {
    if (typeof inputUserId === "string" && inputUserId.trim()) {
      return inputUserId;
    }

    const recentUserId = this.options.getMostRecentlyUpdatedUserId();
    if (!recentUserId) {
      throw new Error("Не удалось определить userId: нет чата для привязки summary.");
    }

    return recentUserId;
  }

  private async resolveOwnerRepo(owner: string | null | undefined, repo: string | null | undefined) {
    const trimmedOwner = typeof owner === "string" ? owner.trim() : "";
    const trimmedRepo = typeof repo === "string" ? repo.trim() : "";

    if (trimmedOwner && trimmedRepo) {
      return {
        owner: trimmedOwner,
        repo: trimmedRepo
      };
    }

    return getGitRemoteOwnerRepo(this.options.gitRemotePath);
  }

  private async resolveBranch(owner: string, repo: string, branch: string | null | undefined) {
    const trimmedBranch = typeof branch === "string" ? branch.trim() : "";
    if (trimmedBranch) {
      return trimmedBranch;
    }

    const repoInfo = await fetchJson<GithubApiRepo>(
      `${this.options.githubApiBaseUrl.replace(/\/$/, "")}/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`,
      this.githubHeaders()
    );

    const defaultBranch = typeof repoInfo.default_branch === "string" && repoInfo.default_branch.trim()
      ? repoInfo.default_branch.trim()
      : "main";
    return defaultBranch;
  }

  private async fetchNewCommits(job: SchedulerJob) {
    const collected: GithubCommit[] = [];
    let page = 1;
    let foundLastSeenSha = job.lastSeenSha === null;
    let reachedLimit = false;
    const maxPages = this.options.maxGitHubCommitsPages ?? MAX_GITHUB_COMMITS_PAGES;

    while (page <= maxPages) {
      const url = new URL(
        `${this.options.githubApiBaseUrl.replace(/\/$/, "")}/repos/${encodeURIComponent(job.owner)}/${encodeURIComponent(job.repo)}/commits`
      );
      url.searchParams.set("sha", job.branch);
      url.searchParams.set("per_page", String(DEFAULT_GITHUB_COMMITS_PER_PAGE));
      url.searchParams.set("page", String(page));

      const apiCommits = await fetchJson<GithubApiCommit[]>(url.toString(), this.githubHeaders());
      const normalized = apiCommits.flatMap((value) => {
        if (!value || typeof value.sha !== "string" || !value.sha.trim()) {
          return [];
        }

        const message = typeof value.commit?.message === "string" ? value.commit.message : "";
        const authorName = typeof value.commit?.author?.name === "string" && value.commit.author.name.trim()
          ? value.commit.author.name.trim()
          : "Unknown author";
        const committedAt = typeof value.commit?.author?.date === "string" ? value.commit.author.date : null;
        const htmlUrl = typeof value.html_url === "string" && value.html_url.trim() ? value.html_url : null;
        const authorLogin =
          value.author && typeof value.author.login === "string" && value.author.login.trim()
            ? value.author.login.trim()
            : null;

        return [
          {
            sha: value.sha,
            shortSha: formatShortSha(value.sha),
            authorName,
            authorLogin,
            message,
            firstLine: normalizeFirstLine(message),
            htmlUrl,
            committedAt
          }
        ];
      });

      if (job.lastSeenSha !== null) {
        const lastSeenIndex = normalized.findIndex((commit) => commit.sha === job.lastSeenSha);

        if (lastSeenIndex >= 0) {
          collected.push(...normalized.slice(0, lastSeenIndex));
          foundLastSeenSha = true;
          break;
        }
      }

      collected.push(...normalized);

      if (apiCommits.length < DEFAULT_GITHUB_COMMITS_PER_PAGE) {
        break;
      }

      page += 1;
    }

    if (page > maxPages) {
      reachedLimit = true;
    }

    return {
      commits: collected,
      foundLastSeenSha,
      reachedLimit
    };
  }

  private appendSummaryToChat(userId: string, summary: SchedulerSummary) {
    const currentState = this.options.getUserState(userId);
    const assistantMessage = {
      id: summary.id,
      role: "assistant" as const,
      content: summary.text,
      meta: {
        origin: "github_commit_summary",
        summaryJobId: summary.jobId,
        repo: `${summary.owner}/${summary.repo}`,
        branch: summary.branch,
        commitCount: summary.commitCount,
        summaryRunId: summary.runId
      }
    };

    this.options.setUserState(userId, {
      ...currentState,
      messages: [...currentState.messages, assistantMessage],
      updatedAt: new Date().toISOString()
    });

    summary.appendedToChat = true;
    void this.options.enqueuePersist();
  }

  private githubHeaders() {
    const headers: Record<string, string> = {
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    };

    if (this.options.githubToken) {
      headers.Authorization = `Bearer ${this.options.githubToken}`;
    }

    return headers;
  }
}

export function createGithubCommitService(options: GithubCommitServiceOptions) {
  return new GithubCommitService(options);
}
