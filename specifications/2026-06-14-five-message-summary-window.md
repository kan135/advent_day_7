# Specification: Five-message summary window

## What changed

- Updated the compact context window in `server/index.ts` so summarization starts after 5 raw message records instead of 10.
- Kept the existing summary behavior: each refresh carries forward the previous `contextSummary.content` and folds in messages that fall out of the raw tail.
- Kept public history responses and compact storage aligned: `contextSummary` plus a maximum of 5 raw messages.

## Files touched

- `server/index.ts`
- `specifications/2026-06-14-compact-summary-card.md`
- `specifications/2026-06-14-five-message-summary-window.md`

## Verification

- `npm run build` passed.
- `git diff --check` passed.
