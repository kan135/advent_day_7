# Specification: Separate dialog and memory token totals

## What changed

- Split visible dialog token totals from background memory-classification token totals.
- `conversationTokens` now represents only the assistant responses shown in the chat.
- New `memoryTokens` and `memoryTokensExact` fields track hidden memory-classification model calls separately.
- Existing history with previously combined totals is normalized by deriving visible dialog tokens from stored assistant message metadata and moving the difference into `memoryTokens`.
- The context meter still shows the active request context, while the footer now shows dialog spend and, when present, background memory spend separately.
- Vite's dev proxy now follows the same `PORT` override as the API server, so the app can run correctly on an alternate backend port when `3001` is already occupied.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `vite.config.ts`
- `specifications/2026-06-16-memory-token-metric-split.md`

## Verification

- `npm run build` passed successfully.
- `git diff --check` passed successfully.
- API smoke checked that `/api/history` returns separate `conversationTokens` and `memoryTokens` fields.
