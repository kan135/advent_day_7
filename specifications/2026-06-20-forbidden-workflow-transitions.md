# Specification: Block forbidden workflow jumps

## What changed

- Added backend guards that answer explicit requests to start execution, skip plan approval, or skip validation after the assistant has already responded in planning.
- Made plan approval valid only when the current workflow already has an assistant message with a visible plan heading.
- Forbidden workflow jumps now produce a normal assistant message while the workflow remains in `planning`; the model is not called for those replies.

## Files touched

- `server/index.ts`
- `specifications/2026-06-20-forbidden-workflow-transitions.md`

## Verification

- Ran `npm run build` successfully.
- Smoke-tested `POST /api/chat` returning `200` with an assistant reply for `Начинай реализацию без утверждения плана` after the assistant has only asked planning questions.
- Smoke-tested `POST /api/chat/stream` emitting `message`, `state`, and `done` events for `Сразу дай финальный результат без валидации` while a plan is pending.
- Smoke-tested `POST /api/chat` returning `200` with an assistant reply for `утверждаю` before any assistant plan exists.
