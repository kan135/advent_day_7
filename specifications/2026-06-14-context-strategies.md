# Specification: Context strategies for DeepSeek chat

## What changed

- Added three server-backed context strategies: `sliding-window`, `sticky-facts`, and `branching`.
- Added a top-of-screen strategy selector in the chat UI with one active strategy at a time.
- Added strategy reset behavior through the UI with confirm, plus server-side reset routes that clear chat state and context.
- Implemented sliding-window trimming to the last 5 messages, sticky facts extraction before the main completion, and branching checkpoint/branch switching endpoints.
- Updated sliding-window optimistic UI so the visible dialog also drops older records immediately when it exceeds 5 messages.
- Exposed sticky facts in the public chat state and added a read-only UI panel showing the facts sent with the last 5 messages.
- Standardized sticky facts around a flat contract: shared context uses `project_brief`, `workflow_state`, `requirements`, `questionnaire_progress`, and `pending_next_step`, while questionnaire answers use paired `question_N` / `answer_N` fields.
- Added server-side sticky fact normalization that removes legacy aggregates such as `answered_questions` and `q1_answer`, canonicalizes questionnaire keys, rejects bare `answer_N` option codes during the repair flow, and keeps general keys ordered before questionnaire pairs.
- Added a one-shot sticky facts repair pass when the model returns forbidden aggregate questionnaire fields or bare option answers, so invalid memory is not silently saved.
- Improved sticky facts extraction so saved memory uses semantic, human-readable facts instead of terse option codes such as `q1_answer: A`.
- Updated the sticky-facts UI to render questionnaire answers as grouped Q/A blocks while leaving non-questionnaire facts as plain key/value rows.
- Preserved existing attachments, token metrics, history migration, and delete-history behavior while extending JSON normalization for the new state fields.

## Files touched

- `server/index.ts`
- `server/sticky-facts.ts`
- `src/App.tsx`
- `src/styles.css`
- `scripts/check-sticky-facts.ts`
- `package.json`
- `specifications/2026-06-14-context-strategies.md`

## Verification

- `npm run check:sticky-facts` passed and printed `sticky-facts normalization check passed`.
- `npm run build` passed after installing local dependencies with `npm install`.
- `git diff --check` passed with no whitespace or patch formatting errors.
- Sanity-checked the running app on `http://localhost:5174/` and the API health endpoint on `http://localhost:3001/api/health`.
- Follow-up verification should confirm sliding-window UI never shows more than 5 records and sticky-facts mode displays the server facts.
- `npm run check:sticky-facts` covers sticky-facts ordering, removal of aggregate keys such as `answered_questions`, and detection of bare `answer_N` option codes before memory is saved.
- Manual sticky-facts quality verification should still confirm a live model response displays questionnaire answers as `question_N` / `answer_N` pairs in the UI.
