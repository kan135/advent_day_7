# Specification: Memory tab reset actions

## What changed

- Made the memory reset button follow the selected memory tab:
  - short-term tab resets the visible chat history and short-term context
  - working tab resets working memory
  - long-term tab resets long-term memory
- Disabled the reset button when the selected memory layer has no content to clear.
- Added `DELETE /api/memory/long-term?userId=...` so the client can clear persisted long-term memory and refresh from the server snapshot.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `specifications/2026-06-16-memory-tab-reset-actions.md`

## Verification

- `npm run build` passed.
