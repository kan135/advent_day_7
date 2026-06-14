# Specification: Hidden context summarization for chat history

## What changed

- Added server-side hidden context summarization for `/api/chat` in `server/index.ts`.
- Kept full visible history in persistence while storing a hidden `contextSummary` with summarized message count and timestamp.
- Split the outgoing model context into a hidden summary plus the last 10 raw user/assistant messages.
- Added a separate hidden DeepSeek summary update request that runs before the main completion and blocks the chat flow on failure.
- Normalized older persisted histories that do not have `contextSummary` without changing the public API shape returned to the client.
- Stripped any client-supplied `contextSummary` during `PUT /api/history` migration/import so hidden summary data remains server-owned.
- Preserved token metrics by excluding misleading per-message `inputTokens` once hidden summary context is active and by counting the summary-update API call in `conversationTokens` when usage data is available.
- Kept `/api/history`, `/api/chat`, `/api/history PUT`, and `/api/history DELETE` responses free of hidden summary data.

## Files touched

- `server/index.ts`
- `specifications/2026-06-13-hidden-context-summarization.md`

## Verification

- `npm run build` passed successfully (`tsc --noEmit` and `vite build` completed without errors).
