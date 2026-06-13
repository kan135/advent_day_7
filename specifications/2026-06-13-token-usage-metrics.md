# Specification: Token usage metrics

## What changed

- Added persisted `inputTokens` for user messages and total conversation token tracking on the server.
- Backfilled old chat history with derived `conversationTokens` and exactness flags.
- Marked legacy histories without assistant usage/context data as approximate instead of reporting a false exact `0` token cost.
- Updated the client to show per-message token summaries and total tokens spent in the dialog.
- Kept legacy localStorage migration compatible with older saved message arrays.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`

## Verification

- `npm run build` passed successfully (`tsc --noEmit` and `vite build` completed without errors).
