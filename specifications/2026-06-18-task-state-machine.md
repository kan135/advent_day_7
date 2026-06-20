# Specification: Workflow FSM with SSE streaming

## What changed

- Added a backend-driven workflow state machine with `planning -> execution -> validation -> done` stages, strict transition helpers, workflow activity logging, and per-workflow IDs in `server/index.ts`.
- Added `POST /api/chat/stream` with SSE events for `workflow`, `activity`, `message`, `state`, `error`, and `done`, while keeping `/api/chat` as a minimal non-stream fallback.
- Updated the React client in `src/App.tsx` to consume SSE via `fetch` and `ReadableStream`, render workflow status/expected action, and show live activity during streaming.
- Adjusted `src/styles.css` for the compact workflow chip, workflow panel, and live activity panel while preserving the existing Telegram-like layout.
- Hardened workflow recovery so execution/validation LLM failures safely finalize the workflow to `done`, validation pass is fail-closed, approval detection only accepts short explicit approvals, and validation completion now emits a final summary message.
- Recovery from execution-stage failures now uses the allowed `execution -> validation -> done` path so the FSM never gets stuck in an invalid terminal state.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-18-task-state-machine.md`

## Verification

- Ran `npm run build` successfully.
