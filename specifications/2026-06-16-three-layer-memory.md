# Specification: Separate short-term, working, and long-term memory

## What changed

- Split persisted memory into three distinct layers:
  - short-term chat history stays in `server/data/chat-history.json`
  - working memory is stored in `server/data/working-memory.json`
  - long-term memory is stored in `server/data/long-term-memory.json`
- Added atomic load/persist helpers, normalization, and validation for the working and long-term stores.
- Updated `/api/chat` to inject long-term and working memory as system context before the raw dialog history, while keeping attachment expansion intact.
- Added a post-answer DeepSeek classification pass that updates working and long-term memory from the latest exchange without failing the main chat response if classification fails.
- Tracked the classification call as separate background memory token usage when usage is available, and marked exactness false when the second call's usage cannot be confirmed.
- Added `GET /api/memory?userId=...` and `DELETE /api/memory/working?userId=...`.
- Updated `/api/history` and `/api/chat` responses to return the combined memory snapshot so the UI can refresh without an extra request.
- Reworked the React UI into a two-column layout with a compact memory inspector, three tabs, and a working-memory reset action.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-16-three-layer-memory.md`

## Verification

- `npm run build` passed successfully after installing dependencies with `npm install`.
