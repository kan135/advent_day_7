# Specification: MCP news pipeline

## What changed

- Added a local stdio MCP server with exactly three tools: `search`, `summarize`, and `saveToFile`.
- Wired `search` to GNews, `summarize` to DeepSeek, and `saveToFile` to a safe markdown output directory under `server/data/mcp-results/`.
- Added Express endpoints for MCP tool listing, pipeline execution, and markdown file retrieval.
- Added a dedicated MCP news panel in the React UI with query, language, max results, stage status, summary preview, and saved-file link.
- Added a smoke-check script that always verifies tool registration and only runs the full pipeline when both API keys are present.
- Added a visible MCP trace in both backend responses and the right-panel UI so tool discovery and each pipeline tool call can be inspected without exposing raw payloads or secrets.

## Files touched

- `package.json`
- `package-lock.json`
- `.env.example`
- `server/deepseek-client.ts`
- `server/index.ts`
- `server/mcp-news-pipeline.ts`
- `server/mcp-news-pipeline-server.ts`
- `server/mcp-news-pipeline-check.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-28-mcp-news-pipeline.md`

## Verification

- `npm run build` passed
- `npm run mcp:check` passed and exercised the full pipeline smoke check
- `git diff --check` passed
