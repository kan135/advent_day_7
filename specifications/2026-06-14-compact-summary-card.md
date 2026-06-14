# Specification: Compact summary card and raw-tail history

## What changed

- Updated `server/index.ts` so public history responses include `contextSummary` and only the last 5 raw message records.
- Changed `/api/chat` to summarize overflow context before the main completion, then persist compact storage with a hidden summary plus a maximum of 5 raw messages.
- Fixed the compaction boundary so raw messages that fall out of the prompt tail are always folded into `contextSummary`, both for legacy full-history state and already compact state.
- Made summary updates fold the previous `contextSummary.content` forward into every new summary, so each refresh rewrites the running summary instead of replacing it with only the newest dropped messages.
- Kept `PUT /api/history` client-safe by stripping any client-supplied `contextSummary` during normalization.
- Updated `src/App.tsx` to track `contextSummary`, render it as a separate top summary card, and clear it with the chat history.
- Adjusted `src/styles.css` for the compact summary block and mobile-safe layout.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-14-compact-summary-card.md`

## Verification

- `npm run build` passed.
- `git diff --check` passed.
