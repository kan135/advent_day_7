# Specification: Assistant invariants

## What changed

- Added per-user assistant invariants as state stored separately from chat messages.
- Added `GET /api/invariants` and `PUT /api/invariants` for explicit invariant management.
- Injected invariants into planning, execution, and validation prompts.
- Made planning fail closed when active invariants cannot be verified, and return a refusal with an allowed alternative when a request violates an invariant.
- Added a compact invariants panel to the chat UI with category selection, text editing, add, delete, and save controls.
- Changed chat clearing so it resets messages and workflow while preserving invariants.

## Files touched

- `server/index.ts`
- `src/App.tsx`
- `src/styles.css`
- `specifications/2026-06-20-assistant-invariants.md`

## Verification

- Ran `npm run build` successfully.
- Ran manual API checks for saving/loading invariants and preserving them after `DELETE /api/history`.
