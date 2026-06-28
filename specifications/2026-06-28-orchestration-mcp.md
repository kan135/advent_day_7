# Specification: Orchestration MCP

## What changed

- Added a multi-server orchestration layer that registers three separate stdio MCP servers: `news-server`, `analysis-server`, and `files-server`.
- Kept the existing `news-pipeline` flow and endpoints intact while adding new orchestration endpoints for tool discovery and a longer research-report flow.
- Added deterministic article ranking, DeepSeek-based Markdown summarization, and safe Markdown persistence under `server/data/mcp-results/`.
- Extended the right-panel UI with orchestration server registry chips, a route timeline, report stages, summary preview, and saved-file output.
- Added a dedicated orchestration smoke check and updated `npm run mcp:check` to cover both the legacy pipeline and the new multi-server flow.
- Discovery is fail-closed for the long flow: `runResearchReport()` now stops on the discover stage unless every required server confirms the expected tools.
- The orchestration smoke check requires live `GNEWS_API_KEY` and `DEEPSEEK_API_KEY` and asserts the successful route timeline is fully `done` with `isError: false`.
- Localized the Orchestration MCP route timeline in the app so phases, statuses, stage names, route reasons, previews, and tool summaries are shown in Russian.
- Moved orchestration decisions to DeepSeek: before every MCP call, the backend asks DeepSeek to choose the next discovered server/tool from the current workflow state, validates that choice, then executes it.
- Extended the orchestration smoke check so every `decide` entry must explicitly show that DeepSeek selected the next tool.
- Added a per-attempt `deepSeekDialog` payload to every `decide` route entry with the backend request JSON, raw DeepSeek response, parsed JSON, validation outcome, and retry history.
- Extended the Orchestration MCP route timeline UI with a Russian раскрываемый full-JSON block for `Запрос backend -> DeepSeek`, `Ответ DeepSeek -> backend`, and `Валидация backend`.
- Tightened the orchestration smoke check so successful `decide` entries must expose a dialog payload, accepted validation, response content, request messages, and no serialized `DEEPSEEK_API_KEY`.

## Files touched

- `server/mcp-orchestration.ts`
- `server/mcp-news-server.ts`
- `server/mcp-analysis-server.ts`
- `server/mcp-files-server.ts`
- `server/mcp-orchestration-check.ts`
- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `package.json`

## Verification

- `npm run build`
- `npm run mcp:check`
- `npm run orchestration:check`
- `git diff --check`
