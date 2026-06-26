# GitHub Commit MCP Scheduler

## What changed

Added a backend GitHub commit scheduler that stores jobs, runs, and summaries in JSON under the server data directory, fetches commits from the GitHub REST API, and appends deterministic summary messages into chat history.

Added a stdio MCP server with four tools:
- `schedule_github_commit_summary`
- `run_github_commit_summary_now`
- `get_commit_summary_report`
- `cancel_github_commit_summary`

Updated the chat UI so backend-injected GitHub summaries render naturally, include a small GitHub auto-summary meta label, and refresh through lightweight polling.

Added an in-app GitHub commit monitor panel for one-window demos. The panel starts the one-minute scheduler for a selected owner/repo, runs a job immediately, refreshes the aggregate report, stops the job, and shows the latest run status without requiring MCP Inspector or DevTools during recording.

Changed zero-commit scheduled runs to append a visible GitHub auto-summary with `Новых коммитов: 0` instead of only recording an internal skipped run. The in-app monitor also refreshes the aggregate report automatically while a job is active.

Changed scheduling to keep only one active job per user/repository/branch. Repeated starts replace the previous matching job, and backend startup prunes persisted duplicate jobs so staggered old jobs cannot make the one-minute demo appear to run every 30-45 seconds.

## Files touched

- `package.json`
- `package-lock.json`
- `server/index.ts`
- `server/github-commit-service.ts`
- `server/github-commit-mcp.ts`
- `server/github-commit-mcp-server.ts`
- `server/github-commit-mcp-check.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-26-github-commit-mcp-scheduler.md`

## Verification

- `npm run mcp:check`
- `npm run build`
