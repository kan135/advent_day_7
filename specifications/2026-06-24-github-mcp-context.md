# Specification: GitHub MCP context in chat

## What changed

- Added a local stdio MCP server around the GitHub REST API with one tool, `github_get_repo`, that returns normalized repository metadata.
- Added an Express-side MCP client path that lists tools, calls `github_get_repo`, and feeds the resulting GitHub context into chat completions as clearly delimited untrusted user-context text before DeepSeek runs.
- Added `GET /api/mcp/tools` so the UI can verify the MCP connection and surface tool availability.
- Added `POST /api/mcp/github-repo` so the UI can invoke `github_get_repo` directly and preview the normalized GitHub repo context without sending a chat message.
- Extended persisted chat messages and the React UI to carry and render `githubContext` on user messages.
- Reworked the GitHub context panel into a compact diagnostics block with an explicit `Проверить MCP tools` button, tool list, and a separate `Вызвать github_get_repo` demo action with result preview.
- Added `npm run mcp:check` for a smoke test against the local stdio MCP server.
- Restored `.env.example` and added `GITHUB_TOKEN`.

## Files touched

- `server/index.ts`
- `server/github-mcp.ts`
- `server/github-mcp-server.ts`
- `server/mcp-check.ts`
- `src/App.tsx`
- `src/styles.css`
- `package.json`
- `package-lock.json`
- `.env.example`
- `specifications/2026-06-24-github-mcp-context.md`

## Verification

- `npm run mcp:check`
- `npm run build`
